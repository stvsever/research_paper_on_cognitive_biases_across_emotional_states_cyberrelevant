"""Stage 23 - leaf-level ECBSS: every emotion x every leaf bias, five models (plan, smoke test, run, assemble).

    python3 src/reliability/09_leaf_rescore.py plan                    # live prices, cost table, cap check; no paid call
    python3 src/reliability/09_leaf_rescore.py balance --key-file <env file>   # top-up check (free)
    python3 src/reliability/09_leaf_rescore.py smoke --max-usd 0.10 --reserve-usd 2.70 --key-file <env file>
    python3 src/reliability/09_leaf_rescore.py run --max-usd 50 --reserve-usd 2.70 --key-file <env file> [--only v41flash,glm] [--parts matrix,retest]
    python3 src/reliability/09_leaf_rescore.py assemble                # rebuild outputs from the caches; no call

Configuration: src/reliability/settings/leaf_rescore.yaml. Outputs: src/review_stages/23_leaf_rescore/.

Design (decided 15 Dec 2026). No model has a special role: the five models (DeepSeek V4.1 Flash with
the probability-weighted readout at temperature 0; Claude Haiku 5.5, GPT-6 Luna, Muse Ember and
GLM-5.3 Flash with k = 5 sampled calls and the sign-conditioned mean) each run four parts:
  matrix       every emotion x every leaf once (pass a1; a1s1 to a1s5 for the sampled coders);
  retest       one more call per emotion (one per sample for the coders) with a seeded random set of
               19 leaves (pass a2): the leaf set of an emotion is drawn once and is the same for every
               model, the presented order is drawn per model and sample;
  components   a second administration of the V-A-C-U-S ratings with the unchanged Stage 22
               instrument (src/reliability/06_full_rescore.py), for every model with fewer than two
               complete administrations in Stage 22; existing ratings are reused;
  sensitivity  sensitivity weights w in [-100, +100]^5 for every leaf (pass w1), batched and
               randomised like the matrix.
The map is the five-model mean (src/reliability/10_leaf_analysis.py).

Instrument. The family-level ECBSS instrument of Stage 22 (src/reliability/_lib.py) applied to single
biases, with its own system prompt (LEAF_SYSTEM_PROMPT): "bias family" is read as "bias", and the list
of cyber contexts is replaced by one broad definition of a cyber-relevant judgment or decision. One
call scores one emotion against a batch of at most 20 leaves (241 leaves -> 13 batches of 19 or 18).
The user prompt names the emotion once, then lists the leaves in a drawn order under neutral item codes
(i01, i02, ... in presented order), each with its label and definition; the family is not shown. The
answer is JSON without a rationale: {"scores": [{"item": "i01", "ecbss": <int>}, ...]}.

Randomisation. For every (model, pass, emotion) a fresh permutation of all leaves is drawn and cut into
batches; the seed is a hash of the stage seed, the model, the pass tag and the emotion. Every scored
cell stores its emotion, leaf, family, cluster, batch, position in the batch, batch size and call id.

Readout. DeepSeek V4.1 Flash (temperature 0, top-20 log-probabilities) is read with the probability-
weighted readout (src/cbias/scoring/probability_weighted.py) at every value in order; the call is
retried unless the readout finds exactly one value per item and each equals the value stated in the
JSON. The other four models give k samples per cell, each from its own call with its own randomised
batching; the cell score is the sign-conditioned mean (Stage 22).

Spend control, cache, retries, dashboard: src/reliability/_rescore_engine.py (shared with Stage 22).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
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

CFG = yaml.safe_load((ROOT / "src/reliability/settings/leaf_rescore.yaml").read_text())
STAGE = ROOT / "src/review_stages/23_leaf_rescore"
OUT, PLAN, SMOKE = STAGE / "outputs", STAGE / "plan", STAGE / "smoke"
TASK, TASK_RETEST, TASK_SENS = "leaf_ecbss", "leaf_retest", "leaf_sensitivity"
TITLE = "STAGE 23  LEAF-LEVEL ECBSS"
DIMS = list(rl.DIMS)
PARTS = ("matrix", "retest", "components", "sensitivity")
DEFAULT_PARTS = ("matrix", "retest", "components")   # the sensitivity weights are not part of the study design
SENS_DRAW = "__leaf_sensitivity__"           # the emotion slot of the sensitivity draws (no lexicon term)

# Failed attempts by model and kind (count, split number, order, parse, HTTP ...), for diagnostics.
ERRS: Counter = Counter()
_ERR_LOCK = threading.Lock()


# ── instrument ───────────────────────────────────────────────────────────────

# The broad definition of a cyber-relevant judgment or decision (design of 15 Dec 2026).
CYBER_CONTEXT = ("a judgment or decision made in a digitally mediated environment in which adversaries, "
                 "platforms or automated systems can exploit or shape it (for example security and privacy "
                 "choices, responses to fraud and social engineering, the evaluation of online information "
                 "including information targeted by influence operations, and interaction with automated or "
                 "AI systems)")

# The leaf-stage system prompt: the Stage 22 ECBSS system prompt (rl.ECBSS_SYSTEM_PROMPT, unchanged for
# the archived family-level reproduction) with the edits in SYSTEM_EDITS. Checked offline.
LEAF_SYSTEM_PROMPT = """You are an expert in cognitive psychology, appraisal theory, and cybersecurity
decision-making. You rate how specific emotional states modulate susceptibility to individual cognitive
biases in cyber-relevant decision contexts. A cyber-relevant decision context is a judgment or
decision made in a digitally mediated environment in which adversaries, platforms or automated
systems can exploit or shape it (for example security and privacy choices, responses to fraud and
social engineering, the evaluation of online information including information targeted by
influence operations, and interaction with automated or AI systems).

The Emotion-Conditioned Bias Shift Score (ECBSS) quantifies that modulation on a signed, symmetric
rubric from -1000 to +1000.

Scale direction. The referent is always an affectively neutral baseline. A positive score means the
emotional state makes bias-consistent responding MORE likely than it is at neutral; a negative score
means it makes bias-consistent responding LESS likely than it is at neutral; zero means no material
change. "Bias-consistent responding" means responding in the direction the bias predicts, not
responding accurately: attenuation is therefore a shift away from the biased response, not an
improvement in mood or in outcome.

Resolution anchors (the same ladder applies mirrored on the negative side):
  +900 to +1000  the state all but determines the biased response; among the largest
                 emotion-cognition effects reported anywhere in the literature
  +600 to +899   strong amplification that would replicate across most samples
  +300 to +599   moderate amplification, comparable to a typical significant laboratory effect
  +100 to +299   small but real amplification
   -99 to  +99   no material change relative to neutral
Use the full range and intermediate values; do not round to multiples of 100 or default to the
midpoint of a band when the evidence points inside it.

Base your judgment on appraisal theory (how the emotion's appraisal dimensions activate versus
suppress the cognitive mechanisms underlying the bias), dual-process theory (System 1/2 balance),
and empirical evidence on emotion-cognition interactions. Amplification is not the default: some
states genuinely suppress some biases, and those cases should receive negative scores."""

SYSTEM_EDITS = [   # (Stage 22 text, leaf text), applied in this order to rl.ECBSS_SYSTEM_PROMPT
    ("modulate susceptibility to cognitive bias\nfamilies in cyber-relevant decision contexts",
     "modulate susceptibility to individual cognitive\nbiases in cyber-relevant decision contexts"),
    (" (phishing detection, software installation decisions,\ntrust assessment of digital communications, "
     "security alert responses, access control decisions).",
     ". A cyber-relevant decision context is a judgment or\ndecision made in a digitally mediated environment "
     "in which adversaries, platforms or automated\nsystems can exploit or shape it (for example security and "
     "privacy choices, responses to fraud and\nsocial engineering, the evaluation of online information "
     "including information targeted by\ninfluence operations, and interaction with automated or AI systems)."),
    ("the direction the bias family predicts", "the direction the bias predicts"),
]

USER_TEMPLATE = """Rate the ECBSS of each of the {n} cognitive biases below for one emotional state.

Emotional state: "{emotion}"

Context: a person experiencing this emotional state is making a cyber-relevant judgment or decision.
Compare that person against the same person in an affectively neutral state facing the same
judgment or decision.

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

# The instrument of the smoke tests of 12 Dec 2026 (instrument hash e59b5fdc6d), kept only to calibrate
# the characters per token of their token profile (`plan`); never sent.
PREVIOUS_INSTRUMENT = {
    "instrument_hash": "e59b5fdc6d",
    "system_edits": [SYSTEM_EDITS[0], SYSTEM_EDITS[2]],
    "user_template": """Rate the ECBSS of each of the {n} cognitive biases below for one emotional state.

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
}}""",
    "smoke": {"readout_emotions": ["alarmed", "amused"], "coder_emotion": "curious", "coder_batches": [1, 2, 12, 13]},
}

# Leaf sensitivity weights: the family-level sensitivity prompt of Stage 22 (rl.BIAS_SYSTEM_PROMPT,
# rl.BIAS_USER_TEMPLATE) adapted to single biases in batches, with the broad cyber context and no rationale.
SENS_SYSTEM_PROMPT = """You are an expert cognitive psychologist specializing in cognitive biases and
their modulation by emotional states in cyber-relevant decision contexts. You provide precise,
research-grade dimensional sensitivity assessments grounded in dual-process theory and appraisal
theory of emotions."""

SENS_USER_TEMPLATE = """Rate how each of the following affective components modulates susceptibility to each of the
{n} cognitive biases below when a person makes a cyber-relevant judgment or decision: one made in a
digitally mediated environment in which adversaries, platforms or automated systems can exploit or
shape it (for example security and privacy choices, responses to fraud and social engineering, the
evaluation of online information including information targeted by influence operations, and
interaction with automated or AI systems).

Components, with the direction each one increases in:
- V (valence): from negative affective tone toward positive affective tone
- A (arousal): from low activation and calm toward high activation and agitation
- C (control): from low perceived control and helplessness toward high control and mastery
- U (uncertainty): from high certainty and predictability toward uncertainty and unexpectedness
- S (social orientation): from self-focused toward other-focused

For each bias and component, rate what happens to susceptibility as that component INCREASES in the
direction named above, holding the other four components fixed:
- Positive score (+1 to +100): increasing the component AMPLIFIES susceptibility to the bias
- Negative score (-100 to -1): increasing the component ATTENUATES susceptibility to the bias
- Zero: the component has little or no effect on the bias

Resolution anchors (mirrored on the negative side): 80-100 dominant driver of the bias;
45-79 substantial driver; 15-44 modest but reliable influence; 1-14 marginal influence.
Use intermediate values; the five components need not sum to anything in particular, and they
need not all be non-zero.

The biases are listed in random order under neutral item codes. Rate each bias on its own, not
relative to the other biases in the list.

{items}

Respond with valid JSON: one entry per item, in the order listed, with no rationale.
{{
  "weights": [
    {{"item": "i01", "V": <integer -100 to +100>, "A": <integer -100 to +100>, "C": <integer -100 to +100>, "U": <integer -100 to +100>, "S": <integer -100 to +100>}},
    ...
    {{"item": "{last}", "V": <integer>, "A": <integer>, "C": <integer>, "U": <integer>, "S": <integer>}}
  ]
}}"""

# Typical answer lines, used only to scale the measured completion tokens per item to the weights answer.
ANSWER_LINE = {"ecbss": '{"item": "i07", "ecbss": -350},',
               "weights": '{"item": "i07", "V": -35, "A": 60, "C": -20, "U": 45, "S": 0},'}


def apply_edits(text: str, edits: list[tuple[str, str]]) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"the Stage 22 system prompt changed; edit not applicable: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def n_batches(n_leaves: int, max_batch: int | None = None) -> int:
    """The fewest batches with at most max_batch leaves each (241 leaves, 20 -> 13)."""
    return -(-int(n_leaves) // int(CFG["max_batch_size"] if max_batch is None else max_batch))


def code(pos: int) -> str:
    return f"i{pos:02d}"


def taxonomy_path() -> Path:
    """The configured taxonomy file (taxonomy_file; the older list taxonomy_files is still read)."""
    cands = [CFG["taxonomy_file"]] if CFG.get("taxonomy_file") else list(CFG.get("taxonomy_files") or [])
    for rel in cands:
        if _abs(rel).exists():
            return _abs(rel)
    raise SystemExit("no taxonomy file found: " + ", ".join(map(str, cands)))


def definitions_path() -> Path | None:
    """The configured leaf-definitions file, or None when the definitions are inline in the taxonomy."""
    d = CFG.get("definitions_file")
    return _abs(d) if d else None


def _leaf_entry(x, fam: str, cl: str) -> dict:
    if isinstance(x, str):
        return {"leaf_id": x, "family": fam, "cluster": cl}
    lid = x.get("leaf_id") or x.get("id") or x.get("key")
    return {"leaf_id": lid, "family": fam, "cluster": cl, "label": x.get("label") or x.get("name"),
            "definition": x.get("definition")}


def load_leaves(path: Path) -> list[dict]:
    """Leaves in taxonomy order: [{leaf_id, family, cluster, label?, definition?}].

    Accepted shapes: {root: {family: {cluster: leaves}}} or {family: {cluster: leaves}}, with leaves a
    dict {leaf_id: {...}} or a list of ids or of dicts with an id; or a flat list of leaf dicts with
    family and cluster ({"leaves": [...]} or a top-level list). Label and definition are read when inline."""
    raw = json.loads(path.read_text())
    out: list[dict] = []
    flat = raw if isinstance(raw, list) else (raw.get("leaves") if isinstance(raw, dict) and
                                              isinstance(raw.get("leaves"), list) else None)
    if flat is not None:
        for x in flat:
            out.append(_leaf_entry(x, str(x.get("family") or ""), str(x.get("cluster") or "")))
    else:
        root = raw["cognitive_biases_in_cyber_relevant_contexts"] if "cognitive_biases_in_cyber_relevant_contexts" in raw \
            else (next(iter(raw.values())) if len(raw) == 1 else raw)
        for fam, clusters in root.items():
            if not isinstance(clusters, dict):
                raise SystemExit(f"{path.name}: family {fam!r} is not a mapping of clusters")
            for cl, leaves in clusters.items():
                if isinstance(leaves, dict):
                    out += [_leaf_entry({"id": k, **(v if isinstance(v, dict) else {})}, fam, cl) for k, v in leaves.items()]
                else:
                    out += [_leaf_entry(x, fam, cl) for x in leaves]
    seen = Counter(x["leaf_id"] for x in out)
    dup = [k for k, v in seen.items() if v > 1]
    if dup:
        raise SystemExit(f"duplicate leaf ids in {path.name}: {dup[:5]}")
    if any(not x["leaf_id"] for x in out):
        raise SystemExit(f"{path.name}: a leaf without an id")
    return out


class Instrument:
    """Leaves, labels, definitions and prompts; `hash` identifies the instrument version (system
    prompt, user template, batching, every label and definition) and is part of every cache id."""

    def __init__(self, require_definitions: bool, system: str = LEAF_SYSTEM_PROMPT,
                 user_template: str = USER_TEMPLATE) -> None:
        self.taxonomy = taxonomy_path()
        self.leaves = load_leaves(self.taxonomy)
        self.ids = [x["leaf_id"] for x in self.leaves]
        self.def_path = definitions_path()
        if self.def_path is not None and not self.def_path.exists():
            raise SystemExit(f"{self.def_path} does not exist (leaf definitions are required)")
        defs = json.loads(self.def_path.read_text()) if self.def_path is not None else {}
        self.meta: dict[str, dict] = {}
        self.missing, self.family_mismatch, self.structure = [], [], []
        for x in self.leaves:
            d = defs.get(x["leaf_id"]) or {}
            definition = str(d.get("definition") or x.get("definition") or "").strip()
            if not definition:
                self.missing.append(x["leaf_id"])
            if d.get("family") and d["family"] != x["family"]:
                self.family_mismatch.append(x["leaf_id"])
            if not str(x["family"]).strip() or not str(x["cluster"]).strip():
                self.structure.append(x["leaf_id"])
            label = str(d.get("label") or x.get("label") or "").strip() or x["leaf_id"].replace("_", " ").capitalize()
            self.meta[x["leaf_id"]] = {"leaf_id": x["leaf_id"], "family": x["family"], "cluster": x["cluster"],
                                       "label": label, "definition": definition}
        self.families = list(dict.fromkeys(x["family"] for x in self.leaves))
        self.clusters = list(dict.fromkeys((x["family"], x["cluster"]) for x in self.leaves))
        if require_definitions:
            if not self.ids or not self.families or not self.clusters:
                raise SystemExit(f"{self.taxonomy.name}: no leaves, families or clusters")
            if self.structure:
                raise SystemExit(f"{len(self.structure)} leaves without a family or cluster in {self.taxonomy.name}: "
                                 + ", ".join(self.structure[:8]))
            if self.missing:
                src = self.def_path.name if self.def_path else self.taxonomy.name
                raise SystemExit(f"{len(self.missing)} of {len(self.ids)} leaves have no definition in {src}: "
                                 f"{', '.join(self.missing[:8])}{' ...' if len(self.missing) > 8 else ''}")
        self.system, self.template = system, user_template
        self.n_batches = n_batches(len(self.ids))
        blob = json.dumps([self.system, self.template, {"max_batch_size": int(CFG["max_batch_size"]),
                                                        "n_batches": self.n_batches},
                           [(i, self.meta[i]["label"], self.meta[i]["definition"]) for i in self.ids]])
        self.hash = hashlib.sha1(blob.encode()).hexdigest()[:10]
        src = self.def_path if self.def_path is not None else self.taxonomy
        self.def_sha1 = hashlib.sha1(src.read_bytes()).hexdigest()[:12]
        self.taxonomy_sha1 = hashlib.sha1(self.taxonomy.read_bytes()).hexdigest()[:12]

    def item_line(self, pos: int, leaf: str) -> str:
        x = self.meta[leaf]
        return f"{code(pos)}. {x['label']}: {x['definition']}" if x["definition"] else f"{code(pos)}. {x['label']}"

    def user_prompt(self, emotion: str, leaves: list[str] | tuple[str, ...]) -> str:
        items = "\n".join(self.item_line(p, leaf) for p, leaf in enumerate(leaves, 1))
        return self.template.format(n=len(leaves), emotion=emotion, items=items, last=code(len(leaves)))


class SensitivityInstrument:
    """Leaf sensitivity weights: batches of at most sensitivity.max_batch_size leaves; `hash` covers the
    prompts, the batching and every label and definition."""

    def __init__(self, inst: Instrument, max_batch: int | None = None) -> None:
        self.inst, self.ids, self.meta = inst, inst.ids, inst.meta
        self.system = SENS_SYSTEM_PROMPT
        self.max_batch = int(CFG["sensitivity"]["max_batch_size"] if max_batch is None else max_batch)
        self.n_batches = n_batches(len(self.ids), self.max_batch)
        blob = json.dumps(["sensitivity", self.system, SENS_USER_TEMPLATE,
                           {"max_batch_size": self.max_batch, "n_batches": self.n_batches},
                           [(i, self.meta[i]["label"], self.meta[i]["definition"]) for i in self.ids]])
        self.hash = hashlib.sha1(blob.encode()).hexdigest()[:10]

    def user_prompt(self, leaves: list[str] | tuple[str, ...]) -> str:
        items = "\n".join(self.inst.item_line(p, leaf) for p, leaf in enumerate(leaves, 1))
        return SENS_USER_TEMPLATE.format(n=len(leaves), items=items, last=code(len(leaves)))


# ── randomisation ────────────────────────────────────────────────────────────

def k_of(m: dict) -> int:
    """Independent passes per cell: k for the sampled coders, 1 for the readout."""
    sc = m["scoring"]
    return int(sc.get("k", 1)) if sc["readout"] == "sample_mean" else 1


def pass_tags(m: dict, adm: str) -> list[tuple[int, str]]:
    """(sample, tag) of every pass of a model in one part: 'a1', or 'a1s1' to 'a1sk' for the coders."""
    k = k_of(m)
    return [(s, adm if k == 1 else f"{adm}s{s}") for s in range(1, k + 1)]


def draw_batches(model_key: str, tag: str, emotion: str, leaf_ids: list[str], n_batch: int,
                 seed: int | None = None) -> list[list[str]]:
    """A fresh permutation of the leaves cut into n_batch batches (sizes differ by at most one),
    seeded by a hash of the stage seed, model, pass tag and emotion."""
    seed = int(CFG["seed"]) if seed is None else seed
    h = hashlib.sha256(f"{seed}|{model_key}|{tag}|{emotion}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
    perm = rng.permutation(len(leaf_ids))
    return [[leaf_ids[i] for i in part] for part in np.array_split(perm, n_batch)]


def retest_set(emotion: str, leaf_ids: list[str], n: int | None = None, seed: int | None = None,
               tag: str | None = None) -> list[str]:
    """The retest leaves of one emotion, in taxonomy order: a seeded random draw without replacement,
    independent of the model, so every model scores the same retest cells."""
    rt = CFG["retest"]
    n = int(rt["leaves_per_emotion"]) if n is None else n
    tag = str(rt["tag"]) if tag is None else tag
    seed = int(CFG["seed"]) if seed is None else seed
    h = hashlib.sha256(f"{seed}|retest|{tag}|{emotion}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
    idx = np.sort(rng.choice(len(leaf_ids), size=min(n, len(leaf_ids)), replace=False))
    return [leaf_ids[i] for i in idx]


def retest_batch(model_key: str, tag: str, emotion: str, leaf_ids: list[str]) -> list[str]:
    """The retest leaves of an emotion in the order presented to one model and sample."""
    return draw_batches(model_key, tag, emotion, retest_set(emotion, leaf_ids), 1)[0]


def matrix_items(m: dict, tag: str, emotions: list[str], inst: Instrument) -> list[tuple[str, tuple]]:
    """[(item id, (emotion, batch number, leaves, call id))]. The id carries a digest of the instrument
    version and the batch content, so a changed taxonomy, definition or seed never reuses a cached answer."""
    items = []
    for e in emotions:
        for b, leaves in enumerate(draw_batches(m["key"], tag, e, inst.ids, inst.n_batches), 1):
            dig = hashlib.sha1(f"{inst.hash}|{','.join(leaves)}".encode()).hexdigest()[:10]
            items.append((f"{e}|b{b:02d}|{dig}", (e, b, tuple(leaves), f"{m['key']}/{tag}/{e}/b{b:02d}")))
    return items


def retest_items(m: dict, tag: str, emotions: list[str], inst: Instrument) -> list[tuple[str, tuple]]:
    """One call per emotion with its retest leaves (the same set for every model)."""
    items = []
    for e in emotions:
        leaves = retest_batch(m["key"], tag, e, inst.ids)
        dig = hashlib.sha1(f"{inst.hash}|retest|{','.join(leaves)}".encode()).hexdigest()[:10]
        items.append((f"{e}|r01|{dig}", (e, 1, tuple(leaves), f"{m['key']}/{tag}/{e}/b01")))
    return items


def sensitivity_items(m: dict, tag: str, sens: SensitivityInstrument) -> list[tuple[str, tuple]]:
    items = []
    for b, leaves in enumerate(draw_batches(m["key"], tag, SENS_DRAW, sens.ids, sens.n_batches), 1):
        dig = hashlib.sha1(f"{sens.hash}|{','.join(leaves)}".encode()).hexdigest()[:10]
        items.append((f"w|b{b:02d}|{dig}", (b, tuple(leaves), f"{m['key']}/{tag}/b{b:02d}")))
    return items


# ── one call: parse, read out, verify ────────────────────────────────────────

def _int_value(v) -> int:
    if isinstance(v, bool):
        raise ValueError("parse: boolean value")
    if isinstance(v, str):
        v = v.strip().lstrip("+")
    fv = float(v)
    if fv != int(fv):
        raise ValueError("parse: non-integer value")
    return int(fv)


def _check_codes(got: list[str], codes: list[str]) -> None:
    if len(got) != len(codes) or set(got) != set(codes):
        raise ValueError(f"count: {len(got)} answers for {len(codes)} items, or item codes differ")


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
        out.append((str(e["item"]).strip(), _int_value(e["ecbss"])))
    _check_codes([c for c, _ in out], codes)
    return out


def parse_weights(body: dict, codes: list[str]) -> list[tuple[str, dict[str, int]]]:
    """The stated (item, {V, A, C, U, S}) in answer order; every code once, every weight in [-100, 100]."""
    obj = _json(body)
    ws = obj.get("weights") if isinstance(obj, dict) else None
    if not isinstance(ws, list):
        raise ValueError("parse: no weights list")
    out = []
    for e in ws:
        if not isinstance(e, dict) or "item" not in e or any(d not in e for d in DIMS):
            raise ValueError("parse: malformed entry")
        vals = {d: _int_value(e[d]) for d in DIMS}
        if any(abs(v) > 100 for v in vals.values()):
            raise ValueError("parse: weight outside -100 to +100")
        out.append((str(e["item"]).strip(), vals))
    _check_codes([c for c, _ in out], codes)
    return out


def verify_readout(stated: list[tuple[str, int]], vals: list[dict]) -> None:
    """The readout must find one value per stated item, in order, each equal to the stated value."""
    if len(vals) != len(stated):
        raise ValueError(f"count: the readout found {len(vals)} values for {len(stated)} items")
    for (c, st), v in zip(stated, vals):
        if int(v["stated"]) != st:
            raise ValueError(f"order: readout mismatch at {c} ({int(v['stated'])} read, {st} stated)")


def read_weights(stated: list[tuple[str, dict[str, int]]], toks: list[dict]) -> dict[str, list[dict]]:
    """Readout of every weight, per component in answer order, checked against the stated JSON."""
    out = {}
    for d in DIMS:
        vals = pw.read_values(toks, d, scale_max=100)     # raises when a number is split across tokens
        verify_readout([(c, st[d]) for c, st in stated], vals)
        out[d] = vals
    return out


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


def score_batch(m: dict, inst: Instrument, x: tuple, *, smoke: bool = False, task: str = TASK) -> dict:
    """One call: one emotion against one batch of leaves; a row with one value per leaf, in presented order."""
    e, b, leaves, call_id = x
    leaves = list(leaves)
    sc = m["scoring"]
    codes = [code(p) for p in range(1, len(leaves) + 1)]
    user = inst.user_prompt(e, leaves)
    base = {"emotion": e, "batch": b, "batch_size": len(leaves), "call_id": call_id, "leaves": leaves}
    task = task + ("_smoke" if smoke else "")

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


def score_weights(m: dict, sens: SensitivityInstrument, x: tuple, *, smoke: bool = False) -> dict:
    """One call: sensitivity weights of one batch of leaves; per component a list in presented order."""
    b, leaves, call_id = x
    leaves = list(leaves)
    sc = m["scoring"]
    codes = [code(p) for p in range(1, len(leaves) + 1)]
    user = sens.user_prompt(leaves)
    base = {"batch": b, "batch_size": len(leaves), "call_id": call_id, "leaves": leaves}
    task = TASK_SENS + ("_smoke" if smoke else "")
    max_tokens = int((CFG["sensitivity"].get("max_tokens") or {}).get(m["key"], 2600))

    def logprob() -> dict:
        try:
            body = call(m, task, sc["endpoint"], sens.system, user, max_tokens=max_tokens,
                        temperature=sc.get("temperature", 0.0), reasoning=sc.get("reasoning"), logprobs=True)
            stated = parse_weights(body, codes)
            toks = _answer_tokens(body)
            if not toks:
                raise ValueError("no log-probabilities returned")
            vals = read_weights(stated, toks)
        except eng.Stopped:
            raise
        except Exception as exc:
            _note(m["key"], exc)
            raise
        pos = {c: i for i, (c, _) in enumerate(stated)}
        row = {**base, "presented_order": [c for c, _ in stated] == codes, "provider": body.get("provider"),
               "generation_id": body.get("id"), "status": "ok"}
        for d in DIMS:
            row[d] = [max(-100.0, min(100.0, vals[d][pos[c]]["value"])) for c in codes]
            row[f"{d}_stated"] = [stated[pos[c]][1][d] for c in codes]
            row[f"{d}_p_sign"] = [vals[d][pos[c]]["p_sign"] for c in codes]
            row[f"{d}_n_candidates"] = [vals[d][pos[c]]["n_candidates"] for c in codes]
        return row

    def sample() -> dict:
        try:
            body = call(m, task, sc["endpoint"], sens.system, user, max_tokens=max_tokens,
                        temperature=sc.get("temperature"), reasoning=sc.get("reasoning"))
            pairs = parse_weights(body, codes)
        except eng.Stopped:
            raise
        except Exception as exc:
            _note(m["key"], exc)
            raise
        st = dict(pairs)
        return {**base, **{d: [st[c][d] for c in codes] for d in DIMS},
                "presented_order": [c for c, _ in pairs] == codes, "provider": body.get("provider"),
                "generation_id": body.get("id"), "status": "ok"}

    r = retry(logprob if sc["readout"] == "logprob" else sample, key=m["key"])
    return r if r.get("status") == "ok" else {**base, **r}


# ── affective components: the unchanged Stage 22 instrument ─────────────────

_M06 = None


def stage22_module():
    """src/reliability/06_full_rescore.py (Stage 22): component prompts, settings and score_emotion."""
    global _M06
    if _M06 is None:
        _M06 = _load_module("full_rescore_for_stage23", "src/reliability/06_full_rescore.py")
    return _M06


def stage22_model(key: str) -> dict:
    return next(m for m in stage22_module().CFG["models"] if m["key"] == key)


def component_administrations(key: str, n_emotions: int | None = None) -> list[str]:
    """Complete Stage 22 V-A-C-U-S administrations of a model (a<n> folders with every emotion rated)."""
    n_emotions = int(CFG["emotions"]) if n_emotions is None else n_emotions
    base = _abs(CFG["components"]["stage22_outputs"]) / key
    out = []
    for p in sorted(base.glob("a*")):
        f = p / "emotion_vacus.csv"
        if not (p.name[1:].isdigit() and f.exists()):
            continue
        df = pd.read_csv(f)
        if "status" in df:
            df = df[df["status"] == "ok"]
        if df["emotion"].nunique() >= n_emotions and df[DIMS].notna().all().all():
            out.append(p.name)
    return out


def components_needed(m: dict) -> list[int]:
    """Administration numbers to elicit for a model: up to components.administrations in all."""
    have = len(component_administrations(m["key"]))
    return list(range(have + 1, int(CFG["components"]["administrations"]) + 1))


def component_items(m22: dict, emotions: list[str]) -> list[tuple[str, str]]:
    sc = m22["scoring"]
    out = []
    for e in emotions:
        blob = json.dumps([rl.emotion_system_prompt(), rl.emotion_user_prompt(e), sc.get("endpoint"),
                           sc.get("temperature"), sc.get("reasoning"), sc.get("readout"), sc.get("k")], default=str)
        out.append((f"{e}|{hashlib.sha1(blob.encode()).hexdigest()[:10]}", e))
    return out


# ── jobs and assembly ────────────────────────────────────────────────────────

def emotions_list() -> list[str]:
    return sorted(rl.load_emotion_lexicon(), key=str.lower)


def _models(only: str | None) -> list[dict]:
    keys = [k for k in (only or "").split(",") if k]
    return [m for m in CFG["models"] if not keys or m["key"] in keys]


def _noop(job: eng.Job) -> None:
    """Outputs are assembled per model and part (assemble_outputs), not per job."""


def _parts(parts: str | None) -> list[str]:
    want = [p for p in (parts or ",".join(DEFAULT_PARTS)).split(",") if p]
    bad = [p for p in want if p not in PARTS]
    if bad:
        raise SystemExit(f"unknown part(s) {bad}; choose from {', '.join(PARTS)}")
    return want


def build_jobs(models: list[dict], emotions: list[str], inst: Instrument, sens: SensitivityInstrument,
               parts: str | None = None) -> list[eng.Job]:
    want, jobs = _parts(parts), []
    rt, wt = str(CFG["retest"]["tag"]), str(CFG["sensitivity"]["tag"])
    for m in models:
        if "matrix" in want:
            for s, tag in pass_tags(m, "a1"):
                j = eng.Job(m, "matrix a1" + (f" sample {s}" if tag != "a1" else ""), f"leaf_{tag}",
                            matrix_items(m, tag, emotions, inst), lambda x, m=m: score_batch(m, inst, x), 1, "scoring",
                            _noop, OUT / m["key"] / "a1" / "cells_long.csv", cache_root=OUT)
                j.part, j.adm, j.sample, j.tag = "matrix", "a1", s, tag
                jobs.append(j)
        if "retest" in want:
            for s, tag in pass_tags(m, rt):
                j = eng.Job(m, f"retest {rt}" + (f" sample {s}" if tag != rt else ""), f"retest_{tag}",
                            retest_items(m, tag, emotions, inst),
                            lambda x, m=m: score_batch(m, inst, x, task=TASK_RETEST), 1, "scoring", _noop,
                            OUT / m["key"] / rt / "cells_long.csv", cache_root=OUT)
                j.part, j.adm, j.sample, j.tag = "retest", rt, s, tag
                jobs.append(j)
        if "sensitivity" in want:
            for s, tag in pass_tags(m, wt):
                j = eng.Job(m, "weights" + (f" sample {s}" if tag != wt else ""), f"sensitivity_{tag}",
                            sensitivity_items(m, tag, sens), lambda x, m=m: score_weights(m, sens, x), 1, "scoring",
                            _noop, OUT / m["key"] / "sensitivity" / "cells_long.csv", cache_root=OUT)
                j.part, j.adm, j.sample, j.tag = "sensitivity", "sensitivity", s, tag
                jobs.append(j)
        if "components" in want:
            for a in components_needed(m):
                m22 = stage22_model(m["key"])
                j = eng.Job(m, f"components a{a}", f"vacus_a{a}", component_items(m22, emotions),
                            lambda e, m22=m22: stage22_module().score_emotion(m22, e), k_of(m22), "scoring", _noop,
                            OUT / m["key"] / f"components_a{a}" / "emotion_vacus.csv", cache_root=OUT)
                j.part, j.adm, j.sample, j.tag = "components", f"components_a{a}", 1, f"a{a}"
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


def explode_weights(row: dict, inst: Instrument, sample: int | None = None) -> list[dict]:
    out = []
    for p, leaf in enumerate(row["leaves"], 1):
        x = inst.meta[leaf]
        cell = {"leaf_id": leaf, "family": x["family"], "cluster": x["cluster"]}
        if sample is not None:
            cell["sample"] = sample
        cell.update({"batch": row["batch"], "position": p, "batch_size": row["batch_size"], "item_code": code(p),
                     "call_id": row["call_id"], **{d: row[d][p - 1] for d in DIMS}})
        for d in DIMS:
            for suf in ("_stated", "_p_sign", "_n_candidates"):
                if d + suf in row:
                    cell[d + suf] = row[d + suf][p - 1]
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


def _meta_common(m: dict, inst: Instrument, emotions: list[str]) -> dict:
    return {"model": m["key"], "label": m["label"], "model_id": m["model"], "readout": m["scoring"]["readout"],
            "endpoint": m["scoring"]["endpoint"], "temperature": m["scoring"].get("temperature"),
            "reasoning": m["scoring"].get("reasoning"), "seed": CFG["seed"],
            "instrument_hash": inst.hash, "taxonomy_file": _rel(inst.taxonomy), "taxonomy_sha1": inst.taxonomy_sha1,
            "definitions_file": _rel(inst.def_path) if inst.def_path else None, "definitions_sha1": inst.def_sha1,
            "leaves": len(inst.ids), "emotions": len(emotions)}


def assemble_scores(js: list[eng.Job], inst: Instrument, emotions: list[str]) -> dict | None:
    """One model, one ECBSS part: the full matrix (a1) or the retest subsample (a2). cells_long.csv,
    cells.csv (coders), ecbss_matrix.csv (a1, complete) or ecbss_retest.csv (a2, complete), for the
    readout ecbss_stated_matrix.csv and readout_diagnostics.json, and run_metadata.json."""
    m, part, adm = js[0].m, js[0].part, js[0].adm
    d = OUT / m["key"] / adm
    rows = [(j, r) for j in js for r in j.rows()]
    if not rows:
        return None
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
        cell_df = long[["emotion", "leaf_id", "family", "cluster", "ecbss", "ecbss_stated"]]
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
        cell_df = cell_df[cell_df["n_samples"] == k]
    expected = len(emotions) * (len(inst.ids) if part == "matrix" else len(retest_set(emotions[0], inst.ids)))
    complete_cells = complete and len(cell_df) == expected and cell_df["ecbss"].notna().all()
    if part == "matrix":
        if complete_cells:
            mat = cell_df.set_index(["emotion", "leaf_id"])["ecbss"].unstack("leaf_id").reindex(index=emotions, columns=inst.ids)
            complete_cells = bool(mat.notna().all().all())
        if complete_cells:
            mat.round(1).rename_axis("emotion").to_csv(d / "ecbss_matrix.csv")
            if readout:
                cell_df.set_index(["emotion", "leaf_id"])["ecbss_stated"].unstack("leaf_id") \
                    .reindex(index=emotions, columns=inst.ids).rename_axis("emotion").to_csv(d / "ecbss_stated_matrix.csv")
    elif complete_cells:
        keep = ["emotion", "leaf_id", "family", "cluster", "ecbss"] + (["ecbss_stated"] if readout else [])
        cell_df[keep].to_csv(d / "ecbss_retest.csv", index=False)
    meta = {**_meta_common(m, inst, emotions), "part": part, "pass": adm,
            "samples_k": None if readout else k, "max_batch_size": CFG["max_batch_size"],
            "batches_per_emotion": inst.n_batches if part == "matrix" else 1,
            "retest_leaves_per_emotion": None if part == "matrix" else int(CFG["retest"]["leaves_per_emotion"]),
            "randomisation_tags": [j.tag for j in js],
            "calls_done": sum(len(j.done) for j in js), "calls_planned": sum(len(j.items) for j in js),
            "cells_long_rows": int(len(long)), "cells_complete": bool(complete_cells),
            "providers": sorted({str(p) for p in long["provider"].dropna().unique()}),
            "assembled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if part == "matrix":
        meta["matrix_complete"] = bool(complete_cells)
    if readout:
        diag = readout_diagnostics(long, [r for _, r in rows])
        (d / "readout_diagnostics.json").write_text(json.dumps(diag, indent=2, default=_py))
        meta["readout_summary"] = {k2: diag[k2] for k2 in ("distinct_values_readout", "distinct_values_stated",
                                                            "r_readout_stated", "share_p_sign_below_0_80")}
    (d / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=_py))
    return {"model": m["key"], "part": adm, "calls": f"{meta['calls_done']}/{meta['calls_planned']}",
            "cells": int(len(cell_df)), "complete": bool(complete_cells)}


def aggregate_weights(long: pd.DataFrame, readout: bool, k: int) -> pd.DataFrame:
    """One row per leaf: the readout (one pass) or, for the coders, per component the sign-conditioned
    mean of the k samples (the sampling analogue of the readout), with the plain mean, SD and samples."""
    rows = []
    for lf, g in long.groupby("leaf_id", sort=False):
        r = {"leaf_id": lf, "family": g["family"].iat[0], "cluster": g["cluster"].iat[0], "n_samples": len(g)}
        if readout:
            for d in DIMS:
                r[d] = float(g[d].iat[0])
                for suf in ("_stated", "_p_sign"):
                    if d + suf in g:
                        r[d + suf] = g[d + suf].iat[0]
        else:
            g = g.sort_values("sample")
            for d in DIMS:
                vals = [int(x) for x in g[d]]
                r[d] = eng.sign_conditioned(vals)[0]
                r[f"{d}_mean_all"] = float(np.mean(vals))
                r[f"{d}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                r[f"{d}_samples"] = json.dumps(vals)
        rows.append(r)
    return pd.DataFrame(rows)


def assemble_sensitivity(js: list[eng.Job], inst: Instrument, sens: SensitivityInstrument,
                         emotions: list[str]) -> dict | None:
    m = js[0].m
    d = OUT / m["key"] / "sensitivity"
    rows = [(j, r) for j in js for r in j.rows()]
    if not rows:
        return None
    d.mkdir(parents=True, exist_ok=True)
    readout = m["scoring"]["readout"] == "logprob"
    long = pd.DataFrame([c for j, r in rows for c in explode_weights(r, inst, None if readout else j.sample)])
    lorder = {lf: i for i, lf in enumerate(inst.ids)}
    long = long.assign(_l=long["leaf_id"].map(lorder)).sort_values(["_l"] + ([] if readout else ["sample"])).drop(columns="_l")
    complete = all(j.complete for j in js)
    if complete:
        for stale in ("cells_long_partial.csv", "weights_partial.csv"):
            (d / stale).unlink(missing_ok=True)
    long.to_csv(d / ("cells_long.csv" if complete else "cells_long_partial.csv"), index=False)
    w = aggregate_weights(long, readout, len(js))
    ok = complete and len(w) == len(inst.ids) and (w["n_samples"] == len(js)).all()
    w.to_csv(d / ("weights.csv" if ok else "weights_partial.csv"), index=False)
    meta = {**_meta_common(m, inst, emotions), "part": "sensitivity", "sensitivity_hash": sens.hash,
            "max_batch_size": sens.max_batch, "batches": sens.n_batches, "samples_k": None if readout else len(js),
            "aggregation": "readout" if readout else "sign-conditioned mean of the samples (plain mean stored)",
            "randomisation_tags": [j.tag for j in js], "calls_done": sum(len(j.done) for j in js),
            "calls_planned": sum(len(j.items) for j in js), "complete": bool(ok),
            "assembled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if readout and "V_stated" in long:
        st = long[[f"{x}_stated" for x in DIMS]].values.ravel().astype(float)
        rv = long[DIMS].values.ravel().astype(float)
        meta["readout_summary"] = {"distinct_values_readout": int(len(np.unique(rv.round(1)))),
                                   "distinct_values_stated": int(len(np.unique(st))),
                                   "r_readout_stated": float(np.corrcoef(rv, st)[0, 1]) if st.std() > 0 else None,
                                   "mean_abs_readout_minus_stated": float(np.abs(rv - st).mean())}
    (d / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=_py))
    return {"model": m["key"], "part": "sensitivity", "calls": f"{meta['calls_done']}/{meta['calls_planned']}",
            "leaves": int(len(w)), "complete": bool(ok)}


def assemble_components(j: eng.Job, emotions: list[str]) -> dict | None:
    rows = j.rows()
    if not rows:
        return None
    d = OUT / j.m["key"] / j.adm
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("emotion")
    df.to_csv(d / ("emotion_vacus.csv" if j.complete else "emotion_vacus_partial.csv"), index=False)
    if j.complete:
        (d / "emotion_vacus_partial.csv").unlink(missing_ok=True)
    m22 = stage22_model(j.m["key"])
    meta = {"model": j.m["key"], "label": j.m["label"], "model_id": m22["model"], "part": "components",
            "administration": j.tag, "instrument": "Stage 22 V-A-C-U-S instrument, unchanged (06_full_rescore.score_emotion)",
            "settings_from": "src/reliability/settings/full_rescore.yaml", "readout": m22["scoring"]["readout"],
            "samples_k": k_of(m22) if m22["scoring"]["readout"] == "sample_mean" else None,
            "endpoint": m22["scoring"]["endpoint"], "temperature": m22["scoring"].get("temperature"),
            "reasoning": m22["scoring"].get("reasoning"),
            "reused_stage22_administrations": component_administrations(j.m["key"]),
            "emotions_done": len(j.done), "emotions": len(emotions), "complete": j.complete,
            "assembled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (d / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=_py))
    return {"model": j.m["key"], "part": j.adm, "emotions": f"{len(j.done)}/{len(j.items)}", "complete": j.complete}


def assemble_outputs(jobs: list[eng.Job], inst: Instrument, sens: SensitivityInstrument, emotions: list[str]) -> list[dict]:
    groups: dict[tuple[str, str], list[eng.Job]] = {}
    for j in jobs:
        groups.setdefault((j.m["key"], j.adm), []).append(j)
    report = []
    for (_, _), js in groups.items():
        part = js[0].part
        if part in ("matrix", "retest"):
            r = assemble_scores(js, inst, emotions)
        elif part == "sensitivity":
            r = assemble_sensitivity(js, inst, sens, emotions)
        else:
            r = assemble_components(js[0], emotions)
        if r:
            report.append(r)
    return report


# ── plan: calls, tokens and cost at live prices ──────────────────────────────

def smoke_spent() -> float:
    """Spend of every smoke test so far (it counts towards the stage cap)."""
    tot = 0.0
    for p in sorted(SMOKE.rglob("smoke_report_*.json")):   # archived smoke tests at earlier batch sizes count too
        try:
            tot += float(json.loads(p.read_text()).get("spend_usd") or 0.0)
        except (json.JSONDecodeError, ValueError):
            continue
    return tot


def _previous_smoke_prompts(inst: Instrument) -> tuple[dict[str, dict], bool]:
    """The prompts of the smoke test of 12 Dec 2026 (previous instrument, same seeded draws), per model:
    characters and items. The flag says whether the rebuilt instrument hash equals the profile's."""
    prev = PREVIOUS_INSTRUMENT
    system = apply_edits(rl.ECBSS_SYSTEM_PROMPT, prev["system_edits"])
    old = Instrument(require_definitions=False, system=system, user_template=prev["user_template"])
    sm, out = prev["smoke"], {}
    for m in CFG["models"]:
        tag = pass_tags(m, "a1")[0][1]
        if m["scoring"]["readout"] == "logprob":
            calls = [(e, lv) for e in sm["readout_emotions"] for lv in draw_batches(m["key"], tag, e, old.ids, old.n_batches)]
        else:
            draw = draw_batches(m["key"], tag, sm["coder_emotion"], old.ids, old.n_batches)
            calls = [(sm["coder_emotion"], draw[b - 1]) for b in sm["coder_batches"]]
        out[m["key"]] = {"prompt_chars": sum(len(old.system) + len(old.user_prompt(e, lv)) for e, lv in calls),
                         "items": sum(len(lv) for _, lv in calls), "calls": len(calls)}
    return out, old.hash == prev["instrument_hash"]


def token_calibration(inst: Instrument) -> dict[str, dict]:
    """Per model, from the smoke-test token profile (smoke/token_profile.json) at the configured batch
    size: characters per prompt token, completion tokens per item (answer without reasoning) and
    reasoning tokens per call, for the matrix task, and for the weights task when measured. A profile
    of the 12 Dec 2026 instrument is read by rebuilding its prompts exactly."""
    p = SMOKE / "token_profile.json"
    prof = json.loads(p.read_text()) if p.exists() else {}
    bat = prof.get("_batching") or {}
    if bat.get("max_batch_size") != int(CFG["max_batch_size"]):
        prof = {}
    prev, exact = (None, False)
    out: dict[str, dict] = {}
    for m in CFG["models"]:
        s = prof.get(m["key"])
        if not s:
            continue
        tasks = s if isinstance(s.get("matrix"), dict) else {"matrix": s}
        mt = tasks.get("matrix") or {}
        if not mt.get("calls"):
            continue
        if "prompt_chars" not in mt:                     # profile of the 12 Dec 2026 instrument
            if prev is None:
                prev, exact = _previous_smoke_prompts(inst)
            pm = prev.get(m["key"])
            if not pm or pm["calls"] != int(mt["calls"]):
                continue
            mt = {**mt, "prompt_chars": pm["prompt_chars"], "items": pm["items"]}
            src = "smoke test 12 Dec 2026" + ("" if exact else " (prompts rebuilt, definitions changed since)")
        else:
            src = "smoke test " + str(bat.get("instrument_hash", ""))
        calls, items = float(mt["calls"]), float(mt["items"])
        r = {"chars_per_token": float(mt["prompt_chars"]) / float(mt["prompt"]),
             "completion_per_item": (float(mt["completion"]) - float(mt["reasoning"])) / items,
             "reasoning_per_call": float(mt["reasoning"]) / calls, "source": src}
        wt = tasks.get("sensitivity") or {}
        if wt.get("calls") and wt.get("items"):
            r["weights_completion_per_item"] = (float(wt["completion"]) - float(wt["reasoning"])) / float(wt["items"])
            r["weights_reasoning_per_call"] = float(wt["reasoning"]) / float(wt["calls"])
        out[m["key"]] = r
    return out


def chars_per_token() -> dict[str, dict]:
    """Characters per prompt token per model (read by the criterion-validity mapping plan)."""
    cal = token_calibration(Instrument(require_definitions=False))
    return {k: {"chars_per_token": v["chars_per_token"], "source": v["source"]} for k, v in cal.items()}


_PRICES: dict[tuple, dict] = {}


def price_of(model_id: str, ep: dict) -> dict:
    """Live price of a pinned endpoint (free OpenRouter endpoint), or the configured ceiling."""
    key = (model_id, json.dumps(ep, sort_keys=True))
    if key not in _PRICES:
        try:
            lv = eng.match_endpoint(eng.live_endpoints(model_id), ep)
        except Exception:  # noqa: BLE001 - the ceiling is the fall-back
            lv = None
        _PRICES[key] = ({"prompt_usd_m": lv["prompt_usd_m"], "completion_usd_m": lv["completion_usd_m"],
                         "source": "live " + lv["tag"], "logprobs": lv["logprobs"], "within_ceiling": lv["within_ceiling"],
                         "live": lv} if lv else
                        {"prompt_usd_m": float(ep["prompt_usd_m"]), "completion_usd_m": float(ep["completion_usd_m"]),
                         "source": "configured ceiling (no live endpoint)", "logprobs": None, "within_ceiling": None,
                         "live": None})
    return _PRICES[key]


def _usd(p_tok: float, c_tok: float, price: dict) -> float:
    return (p_tok * price["prompt_usd_m"] + c_tok * price["completion_usd_m"]) / 1e6


def _ledger_profile(path: Path) -> dict[tuple[str, str], dict]:
    """Calls and mean tokens per call by (model, task) in a spend ledger."""
    if not path.exists():
        return {}
    led = pd.read_json(path, lines=True)
    g = led.groupby(["model", "task"]).agg(calls=("usd", "size"), usd=("usd", "sum"), prompt=("prompt", "mean"),
                                          completion=("completion", "mean"), reasoning=("reasoning", "mean"))
    return {k: v.to_dict() for k, v in g.iterrows()}


def benchmark_forecasts_per_100(prof22: dict) -> list[dict]:
    """(e) Per-contrast forecasts, every model, one administration of the configured regime, per 100
    contrasts: tokens per paid call and paid calls per stored forecast from the Stage 22 run."""
    bm = CFG["benchmark"]
    regime, adm = str(bm["forecast_regime"]), int(bm["forecast_administrations"])
    s22 = _abs(bm["stage22_outputs"])
    rows = []
    for m in CFG["models"]:
        m22 = stage22_model(m["key"])
        st = prof22.get((m["key"], f"forecast_{regime}"))
        stored = 0
        for f in sorted((s22 / m["key"]).glob(f"forecast_{regime}_r*.csv")):
            df = pd.read_csv(f)
            stored += int((df["status"] == "ok").sum()) if "status" in df else len(df)
        price = price_of(m22["model"], m22["forecasts"]["endpoint"])
        if st and stored:
            paid = st["calls"] / stored
            p_tok, c_tok, src = st["prompt"], st["completion"], f"Stage 22 forecasts ({int(st['calls'])} paid calls, {stored} forecasts)"
        else:
            ref = stage22_module().CFG["reference_tokens"]["deliberative_cost_per_contrast_panel_usd"][m["key"]]
            paid, p_tok = 1.0, 1650.0
            c_tok = max(0.0, (ref["usd"] - p_tok * ref["prompt_usd_m"] / 1e6) / (ref["completion_usd_m"] / 1e6))
            src = "Stage 20 panel cost per contrast"
        usd = 100 * adm * paid * _usd(p_tok, c_tok, price)
        rows.append({"model": m["key"], "label": m["label"], "part": "e_forecasts_per_100",
                     "calls": round(100 * adm * paid), "prompt_tokens_per_call": round(p_tok),
                     "completion_tokens_per_call": round(c_tok), "paid_calls_per_forecast": round(paid, 3),
                     "prompt_usd_m": price["prompt_usd_m"], "completion_usd_m": price["completion_usd_m"],
                     "price_source": price["source"], "usd": usd, "token_source": src})
    return rows


def benchmark_mapping_per_100() -> list[dict]:
    """(f) The leaf mapping step of the criterion-validity analysis, per 100 contrasts, at live prices,
    with the codebook of the configured taxonomy (src/reliability/11_leaf_criterion_validity.py)."""
    m11 = _load_module("leaf_criterion_validity_for_plan", "src/reliability/11_leaf_criterion_validity.py")
    cb, con = m11.Codebook(), m11.load_contrasts()
    cp = m11.cost_plan(cb, con, m11.coder_models(), live=True)
    n = max(1, int(cp["contrasts"]))
    return [{"model": r["coder"], "label": r["label"], "part": "f_mapping_per_100", "calls": 100,
             "prompt_tokens_per_call": r["prompt_tokens_per_call"], "completion_tokens_per_call": r["completion_tokens_per_call"],
             "prompt_usd_m": r["prompt_usd_m"], "completion_usd_m": r["completion_usd_m"], "price_source": r["source"],
             "usd": r["usd"] / n * 100, "token_source": f"codebook {cp['system_prompt_chars']:,} characters; "
                                                      f"{r['chars_per_token']} characters per token ({r['token_calibration']}); "
                                                      f"{r['completion_tokens_per_call']} completion tokens assumed"}
            for r in cp["by_coder"]]


def plan(write: bool = True, quiet: bool = False) -> dict:
    """Cost of the stage at live prices: (a) the full matrix, (b) the retest subsample, (c) the component
    retest, (d) the leaf weights, and per 100 benchmark contrasts (e) the forecasts and (f) the mapping;
    totals for the expected benchmark sizes. SystemExit when the leaf parts with margin, the smoke tests
    and the benchmark reservation exceed the cap."""
    inst = Instrument(require_definitions=False)
    sens = SensitivityInstrument(inst)
    alt = SensitivityInstrument(inst, max_batch=1)
    cap, margin = float(CFG["cap_usd"]), float(CFG["margin"])
    E = int(CFG["emotions"])
    names = emotions_list()
    cal = token_calibration(inst)
    prof22 = _ledger_profile(_abs(CFG["benchmark"]["stage22_outputs"]) / "spend_ledger.jsonl")
    L, nb = len(inst.ids), inst.n_batches
    item_chars = {lf: len(inst.item_line(1, lf)) + 1 for lf in inst.ids}       # + 1: the line break
    n_rt = len(retest_set(names[0], inst.ids))
    # characters per pass, from the actual prompts (one draw; every pass has the same total)
    mat_chars = float(np.mean([sum(len(inst.system) + len(inst.user_prompt(e, lv))
                                   for lv in draw_batches("plan", "a1", e, inst.ids, nb)) for e in names])) * E
    rt_chars = float(np.mean([len(inst.system) + len(inst.user_prompt(e, retest_set(e, inst.ids))) for e in names])) * E
    w_chars = float(sum(len(sens.system) + len(sens.user_prompt(lv)) for lv in draw_batches("plan", "w1", SENS_DRAW, inst.ids, sens.n_batches)))
    w1_chars = float(sum(len(alt.system) + len(alt.user_prompt([lf])) for lf in inst.ids))
    fixed_chars = (mat_chars - E * sum(item_chars.values())) / (E * nb)        # per call: system prompt and template
    item_mean = float(np.mean(list(item_chars.values())))
    line_ratio = len(ANSWER_LINE["weights"]) / len(ANSWER_LINE["ecbss"])
    rows, checks, formula = [], [], []
    for m in CFG["models"]:
        ep = m["scoring"]["endpoint"]
        price = price_of(m["model"], ep)
        needs_lp = m["scoring"]["readout"] == "logprob"
        lv = price["live"]
        checks.append({"model": m["key"], "provider": ep["provider"], "live": lv,
                       "flag": "MISSING" if not lv else ("no logprobs" if needs_lp and not lv["logprobs"] else
                                                          ("above ceiling" if not lv["within_ceiling"] else "ok"))})
        k = k_of(m)
        c = cal.get(m["key"])
        if c:
            cpt, c_item, r_call, src = c["chars_per_token"], c["completion_per_item"], c["reasoning_per_call"], c["source"]
        else:                                             # no smoke test at this batch size: configured estimates
            t = CFG["default_tokens"][m["key"]]
            per_call_chars = mat_chars / (E * nb)
            cpt, c_item, r_call, src = per_call_chars / float(t["prompt"]), float(t["completion"]) / (L / nb), 0.0, \
                "estimate (no smoke test yet)"
        wc_item = c.get("weights_completion_per_item", c_item * line_ratio) if c else c_item * line_ratio
        wr_call = c.get("weights_reasoning_per_call", r_call) if c else r_call
        w_src = src + ("" if c and "weights_completion_per_item" in c else "; answer length scaled from the matrix")

        def add(part, calls, p_tok, c_tok, token_source, price_=price, note=""):
            usd = _usd(p_tok, c_tok, price_)
            rows.append({"model": m["key"], "label": m["label"], "part": part, "readout": m["scoring"]["readout"], "k": k,
                         "calls": int(round(calls)), "prompt_tokens_per_call": round(p_tok / max(calls, 1)),
                         "completion_tokens_per_call": round(c_tok / max(calls, 1)),
                         "prompt_usd_m": price_["prompt_usd_m"], "completion_usd_m": price_["completion_usd_m"],
                         "price_source": price_["source"], "usd": usd, "usd_with_margin": usd * (1 + margin),
                         "token_source": token_source, "note": note})
        # (a) the full matrix: E x nb calls per pass, k passes
        add("a_matrix", k * E * nb, k * mat_chars / cpt, k * (c_item * E * L + r_call * E * nb), src)
        # (b) the retest subsample: one call of n_rt leaves per emotion and pass
        add("b_retest", k * E, k * rt_chars / cpt, k * (c_item * E * n_rt + r_call * E), src)
        # (c) the component retest: Stage 22 instrument, tokens per call of the Stage 22 run
        need = components_needed(m)
        m22 = stage22_model(m["key"])
        k22 = k_of(m22)
        st = prof22.get((m["key"], "vacus"))
        p22 = price_of(m22["model"], m22["scoring"]["endpoint"])
        n_c = len(need) * E * k22
        if st:
            add("c_components", n_c, n_c * st["prompt"], n_c * st["completion"],
                f"Stage 22 V-A-C-U-S calls ({int(st['calls'])})", p22,
                "reuses Stage 22 " + ", ".join(component_administrations(m["key"])) if not need else
                f"reuses Stage 22 {', '.join(component_administrations(m['key']))}; elicits administration "
                + ", ".join(f"a{a}" for a in need) + (f" with k = {k22}" if k22 > 1 else ""))
        else:
            add("c_components", n_c, n_c * 2150.0, n_c * 380.0, "Stage 20 panel averages", p22)
        # (d) the leaf weights: sens.n_batches calls per pass (the chosen batching)
        add("d_weights", k * sens.n_batches, k * w_chars / cpt, k * (wc_item * L + wr_call * sens.n_batches), w_src)
        rows[-1]["note"] = f"batches of at most {sens.max_batch} leaves"
        # the alternative: one leaf per call (for the justification of the batching)
        usd_alt = _usd(k * w1_chars / cpt, k * (wc_item * L + wr_call * L), price)
        rows[-1]["usd_one_leaf_per_call"] = usd_alt
        # matrix at leaf count L: USD = E x (ceil(L / B) x F + L x V)
        formula.append({"model": m["key"], "F_usd_per_batch": k * _usd(fixed_chars / cpt, r_call, price),
                        "V_usd_per_leaf": k * _usd(item_mean / cpt, c_item, price)})
    df = pd.DataFrame(rows)
    bench = pd.DataFrame(benchmark_forecasts_per_100(prof22) + benchmark_mapping_per_100())
    bench["usd_with_margin"] = bench["usd"] * (1 + margin)
    smoke_usd = smoke_spent()
    leaf = {p: float(df.loc[df["part"] == p, "usd"].sum()) for p in ("a_matrix", "b_retest", "c_components", "d_weights")}
    leaf_usd = float(sum(leaf.values()))
    leaf_m = leaf_usd * (1 + margin)
    b100 = {p: float(bench.loc[bench["part"] == p, "usd"].sum()) for p in ("e_forecasts_per_100", "f_mapping_per_100")}
    b100_usd = float(sum(b100.values()))
    b100_m = b100_usd * (1 + margin)
    sizes = [int(x) for x in CFG["benchmark"]["contrast_sizes"]]
    totals = [{"contrasts": n, "leaf_stage_usd": leaf_usd, "benchmark_usd": b100_usd * n / 100, "smoke_spent_usd": smoke_usd,
               "total_usd": leaf_usd + b100_usd * n / 100 + smoke_usd,
               "total_usd_with_margin": leaf_m + b100_m * n / 100 + smoke_usd,
               "within_cap": leaf_m + b100_m * n / 100 + smoke_usd <= cap} for n in sizes]
    n_res = int(CFG["benchmark"].get("reserve_contrasts") or 0)
    reservation = b100_m * n_res / 100
    committed = leaf_m + smoke_usd + reservation
    F = sum(f["F_usd_per_batch"] for f in formula)
    V = sum(f["V_usd_per_leaf"] for f in formula)
    B = int(CFG["max_batch_size"])
    at = {n: E * (math.ceil(n / B) * F + n * V) for n in sorted({L, 150, 200, 300, 400})}
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cap_usd": cap, "margin": margin,
           "instrument_hash": inst.hash, "sensitivity_hash": sens.hash, "taxonomy_file": _rel(inst.taxonomy),
           "leaves": L, "emotions": E, "batches_per_emotion": nb, "retest_leaves_per_emotion": n_rt,
           "smoke_spent_usd": smoke_usd, "parts_usd": leaf, "planned_usd": leaf_usd, "planned_usd_with_margin": leaf_m,
           "benchmark": {"per_100_usd": b100, "per_100_total_usd": b100_usd, "per_100_total_usd_with_margin": b100_m,
                         "reserve_contrasts": n_res, "reservation_usd_with_margin": reservation, "totals": totals},
           "committed_usd": committed, "within_cap": committed <= cap, "endpoints": checks,
           "by_model": df.to_dict("records"), "benchmark_by_model": bench.to_dict("records"),
           "matrix_formula": {"emotions": E, "max_batch_size": B, "F_usd_per_batch": F, "V_usd_per_leaf": V,
                              "by_model": formula, "fixed_prompt_chars_per_call": fixed_chars,
                              "mean_item_chars": item_mean, "usd_at": at,
                              "usd_at_with_margin": {n: v * (1 + margin) for n, v in at.items()}},
           "weights_batching": {"chosen_max_batch_size": sens.max_batch, "usd_batched": leaf["d_weights"],
                                "usd_one_leaf_per_call": float(df.loc[df["part"] == "d_weights", "usd_one_leaf_per_call"].sum()),
                                "calls_batched": int(df.loc[df["part"] == "d_weights", "calls"].sum()),
                                "calls_one_leaf_per_call": int(sum(k_of(m) * L for m in CFG["models"]))},
           "token_calibration": cal}
    if write:
        PLAN.mkdir(parents=True, exist_ok=True)
        pd.concat([df, bench], ignore_index=True).to_csv(PLAN / "cost_plan_by_model.csv", index=False)
        (PLAN / "cost_plan.json").write_text(json.dumps(res, indent=2, default=float))
        (PLAN / "cost_table.md").write_text(cost_table_md(res, df, bench))
    if not quiet:
        print(cost_table_md(res, df, bench))
        for c in checks:
            lv = c["live"]
            print(f"  {c['model']:9s} {c['provider']:10s} -> {lv['tag'] if lv else '-'}  "
                  f"{(lv['prompt_usd_m'] if lv else float('nan')):.3f}/{(lv['completion_usd_m'] if lv else float('nan')):.3f} "
                  f"per M  {c['flag']}")
    if committed > cap:
        raise SystemExit(f"PLAN EXCEEDS THE CAP: USD {committed:.2f} committed (leaf parts with margin, smoke tests and the "
                         f"benchmark reservation of {n_res:,} contrasts) > cap USD {cap:.2f}.")
    bad = [c for c in checks if c["flag"] in ("MISSING", "no logprobs")]
    if bad:
        raise SystemExit("endpoint problem: " + ", ".join(f"{c['model']} {c['flag']}" for c in bad))
    return res


def _f(x: float) -> str:
    return f"{x:,.2f}"


def cost_table_md(res: dict, df: pd.DataFrame, bench: pd.DataFrame) -> str:
    mg = 1 + res["margin"]
    pct = int(round(100 * res["margin"]))
    lab = {r["model"]: r["label"] for r in res["by_model"]}
    parts = [("a_matrix", "(a) Matrix"), ("b_retest", "(b) Retest"), ("c_components", "(c) Component retest"),
             ("d_weights", "(d) Leaf weights")]
    bparts = [("e_forecasts_per_100", "(e) Forecasts per 100 contrasts"), ("f_mapping_per_100", "(f) Mapping per 100 contrasts")]
    L = ["# Stage 23 cost plan", "",
         f"Generated by `python3 src/reliability/09_leaf_rescore.py plan` on {res['checked_utc']}, at the live OpenRouter "
         f"prices of the pinned endpoints. {res['emotions']} emotions x {res['leaves']} leaves ({res['taxonomy_file']}), "
         f"{res['batches_per_emotion']} batches per emotion, {res['retest_leaves_per_emotion']} retest leaves per emotion. "
         f"Each cell: USD without margin, then with the {pct}% margin.", "",
         "## Per model and part", "",
         "| Model | " + " | ".join(p[1] for p in parts) + " | Leaf stage (a to d) | " + " | ".join(p[1] for p in bparts) + " |",
         "| --- | " + " | ".join("---:" for _ in parts) + " | ---: | " + " | ".join("---:" for _ in bparts) + " |"]
    keys = list(dict.fromkeys(list(df["model"]) + list(bench["model"])))
    for k in keys:
        cells = []
        for p, _ in parts:
            v = float(df.loc[(df["model"] == k) & (df["part"] == p), "usd"].sum())
            cells.append(f"{_f(v)} / {_f(v * mg)}" if v else "0.00")
        tot = float(df.loc[df["model"] == k, "usd"].sum())
        bcells = []
        for p, _ in bparts:
            sel = (bench["model"] == k) & (bench["part"] == p)
            v = float(bench.loc[sel, "usd"].sum())
            bcells.append(f"{_f(v)} / {_f(v * mg)}" if sel.any() else "-")
        L.append(f"| {lab.get(k, k)} | " + " | ".join(cells) + f" | {_f(tot)} / {_f(tot * mg)} | " + " | ".join(bcells) + " |")
    tot_cells = [f"**{_f(res['parts_usd'][p])} / {_f(res['parts_usd'][p] * mg)}**" for p, _ in parts]
    btot = [f"**{_f(res['benchmark']['per_100_usd'][p])} / {_f(res['benchmark']['per_100_usd'][p] * mg)}**" for p, _ in bparts]
    L.append("| **Total** | " + " | ".join(tot_cells) + f" | **{_f(res['planned_usd'])} / {_f(res['planned_usd_with_margin'])}** | "
             + " | ".join(btot) + " |")
    L += ["", "## Totals for the expected benchmark sizes, against the cap", "",
          f"Total = leaf stage (a to d) + contrasts / 100 x (e + f) + the smoke tests already spent "
          f"(USD {_f(res['smoke_spent_usd'])}). Per 100 contrasts: USD {_f(res['benchmark']['per_100_total_usd'])} "
          f"({_f(res['benchmark']['per_100_total_usd_with_margin'])} with margin).", "",
          f"| Contrasts | Leaf stage | Benchmark (e + f) | Smoke tests | Total | Total with {pct}% margin | Within USD {res['cap_usd']:.0f} |",
          "| ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for t in res["benchmark"]["totals"]:
        L.append(f"| {t['contrasts']:,} | {_f(t['leaf_stage_usd'])} | {_f(t['benchmark_usd'])} | {_f(t['smoke_spent_usd'])} | "
                 f"{_f(t['total_usd'])} | {_f(t['total_usd_with_margin'])} | {'yes' if t['within_cap'] else 'NO'} |")
    b = res["benchmark"]
    L += ["", f"`run` starts only when the leaf stage with margin (USD {_f(res['planned_usd_with_margin'])}), the smoke tests "
              f"(USD {_f(res['smoke_spent_usd'])}) and the benchmark reservation for {b['reserve_contrasts']:,} contrasts with "
              f"margin (USD {_f(b['reservation_usd_with_margin'])}) fit the cap: USD {_f(res['committed_usd'])} of "
              f"USD {res['cap_usd']:.2f} ({'within the cap' if res['within_cap'] else 'EXCEEDS THE CAP'}). Its spend cap "
              f"keeps the reservation for the benchmark.", "",
          "## Calls and tokens per call", "",
          "| Model | Part | Calls | Tokens per call (prompt / completion) | Price per M (prompt / completion) | USD | Token source |",
          "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    names = dict(parts + bparts)
    for r in list(df.to_dict("records")) + list(bench.to_dict("records")):
        L.append(f"| {lab.get(r['model'], r['model'])} | {names[r['part']]} | {int(r['calls']):,} | "
                 f"{int(r['prompt_tokens_per_call']):,} / {int(r['completion_tokens_per_call']):,} | "
                 f"{r['prompt_usd_m']:.3f} / {r['completion_usd_m']:.3f} | {r['usd']:.3f} | {r['token_source']}"
                 + (f"; {r['note']}" if isinstance(r.get("note"), str) and r.get("note") else "") + " |")
    fm = res["matrix_formula"]
    L += ["", "## The matrix at leaf count L", "",
          f"USD_matrix(L) = {fm['emotions']} x (ceil(L / {fm['max_batch_size']}) x F + L x V), with "
          f"F = USD {fm['F_usd_per_batch']:.6f} per batch (the fixed part of a call: system prompt, template and reasoning, "
          f"summed over the five models and their k passes) and V = USD {fm['V_usd_per_leaf']:.6f} per leaf (item line and "
          f"answer, summed likewise); times {mg:.2f} with the margin. V assumes the mean item line of the current definitions "
          f"({fm['mean_item_chars']:.0f} characters); longer definitions raise it in proportion.", "",
          "| L | " + " | ".join(f"{n:,}" for n in fm["usd_at"]) + " |",
          "| --- | " + " | ".join("---:" for _ in fm["usd_at"]) + " |",
          "| USD | " + " | ".join(_f(v) for v in fm["usd_at"].values()) + " |",
          f"| USD with {pct}% margin | " + " | ".join(_f(v) for v in fm["usd_at_with_margin"].values()) + " |",
          "", f"The retest does not depend on L. The leaf weights cost about USD {res['parts_usd']['d_weights'] / res['leaves']:.4f} "
              "per leaf. The mapping codebook grows with L as well; its cost is recomputed from the configured taxonomy.", "",
          "## Leaf weights: batches against one leaf per call", "",
          "| Option | Calls | USD | USD with margin |", "| --- | ---: | ---: | ---: |"]
    wb = res["weights_batching"]
    L.append(f"| Batches of at most {wb['chosen_max_batch_size']} leaves (configured) | {wb['calls_batched']:,} | "
             f"{_f(wb['usd_batched'])} | {_f(wb['usd_batched'] * mg)} |")
    L.append(f"| One leaf per call | {wb['calls_one_leaf_per_call']:,} | {_f(wb['usd_one_leaf_per_call'])} | "
             f"{_f(wb['usd_one_leaf_per_call'] * mg)} |")
    srcs = sorted({str(v.get("source")) for v in res["token_calibration"].values()}) or ["configured estimates"]
    L += ["", "Token calibration of (a), (b) and (d): " + "; ".join(srcs) + ". Prompt tokens are the characters of the "
          "actual prompts divided by the characters per token measured in the smoke test; completion tokens are the "
          "measured tokens per item plus the measured reasoning per call. The weights answer is scaled from the matrix "
          "answer by the length of a typical answer line until a smoke test measures it."]
    return "\n".join(L) + "\n"


# ── smoke test ───────────────────────────────────────────────────────────────

def _summ_scores(rows: list[dict], items: list[tuple], inst: Instrument, key: str, largest: int) -> tuple[dict, list[dict]]:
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
            "errors": sorted({str(r.get("status"))[:160] for r in rows if r.get("status") != "ok"}),
            "providers": sorted({str(r.get("provider")) for r in ok})}
    if ok and "stated" in ok[0]:
        st = [c["ecbss_stated"] for c in cells]
        summ.update({"distinct_values_stated": len(set(st)),
                     "stated_share_multiple_of_50": round(float(np.mean([v % 50 == 0 for v in st])), 3),
                     "n_candidates_min": int(min(c["n_candidates"] for c in cells)),
                     "p_mode_median": round(float(np.median([c["p_mode"] for c in cells])), 3),
                     "share_p_sign_below_0_80": round(float(np.mean([c["p_sign"] < 0.8 for c in cells])), 3),
                     "mean_abs_readout_minus_stated": round(float(np.mean([abs(c["ecbss"] - c["ecbss_stated"])
                                                                            for c in cells])), 1)})
    return summ, cells


def smoke(max_usd: float, reserve_usd: float, only: str | None) -> None:
    """A few real calls per model with the instrument of this design: matrix batches, one retest call
    per smoke emotion and the configured weight batches. Measures the token profile that `plan` uses."""
    SMOKE.mkdir(parents=True, exist_ok=True)
    inst = Instrument(require_definitions=False)
    sens = SensitivityInstrument(inst)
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
    rt, wt = str(CFG["retest"]["tag"]), str(CFG["sensitivity"]["tag"])
    report: dict = {}
    sent: dict[tuple[str, str], dict] = {}
    for m in _models(only):
        tag, rtag, wtag = pass_tags(m, "a1")[0][1], pass_tags(m, rt)[0][1], pass_tags(m, wt)[0][1]
        readout = m["scoring"]["readout"] == "logprob"
        emos = list(sm["readout_emotions"]) if readout else [sm["coder_emotion"]]
        if readout:
            mat = [(e, b, tuple(lv), f"{m['key']}/{tag}/{e}/b{b:02d}") for e in emos
                   for b, lv in enumerate(draw_batches(m["key"], tag, e, inst.ids, nb), 1)]
        else:
            draw = draw_batches(m["key"], tag, emos[0], inst.ids, nb)
            mat = [(emos[0], b, tuple(draw[b - 1]), f"{m['key']}/{tag}/{emos[0]}/b{b:02d}") for b in sm["coder_batches"]]
        if not any(len(x[2]) == largest for x in mat):
            raise SystemExit(f"smoke selection for {m['key']} has no call of the largest batch size ({largest})")
        ret = [(e, 1, tuple(retest_batch(m["key"], rtag, e, inst.ids)), f"{m['key']}/{rtag}/{e}/b01") for e in emos]
        wdraw = draw_batches(m["key"], wtag, SENS_DRAW, sens.ids, sens.n_batches)
        wit = [(b, tuple(wdraw[b - 1]), f"{m['key']}/{wtag}/b{b:02d}") for b in sm["sensitivity_batches"] if b <= len(wdraw)]
        print(f"[{m['key']}] {m['model']}: {len(mat)} matrix, {len(ret)} retest and {len(wit)} weight calls")
        r_mat = eng.par(mat, lambda x, m=m: score_batch(m, inst, x, smoke=True), f"{m['key']} matrix", workers=16)
        r_ret = eng.par(ret, lambda x, m=m: score_batch(m, inst, x, smoke=True, task=TASK_RETEST), f"{m['key']} retest", workers=4)
        r_w = eng.par(wit, lambda x, m=m: score_weights(m, sens, x, smoke=True), f"{m['key']} weights", workers=4)
        for task, its, chars in (("matrix", mat, [len(inst.system) + len(inst.user_prompt(x[0], x[2])) for x in mat]),
                                 ("retest", ret, [len(inst.system) + len(inst.user_prompt(x[0], x[2])) for x in ret]),
                                 ("sensitivity", wit, [len(sens.system) + len(sens.user_prompt(x[1])) for x in wit])):
            sent[(m["key"], task)] = {"items": sum(len(x[2] if task != "sensitivity" else x[1]) for x in its),
                                      "calls_sent": len(its), "prompt_chars": sum(chars)}
        s_mat, c_mat = _summ_scores(r_mat, mat, inst, m["key"], largest)
        s_ret, c_ret = _summ_scores(r_ret, ret, inst, m["key"], len(retest_set(emos[0], inst.ids)))
        ok_w = [r for r in r_w if r.get("status") == "ok"]
        c_w = [c for r in ok_w for c in explode_weights(r, inst)]
        s_w = {"calls_ok": f"{len(ok_w)}/{len(wit)}",
               "leaves_read": f"{len(c_w)}/{sum(len(x[1]) for x in wit)}",
               "every_weight_in_range": all(abs(c[d]) <= 100 for c in c_w for d in DIMS),
               "answered_in_presented_order": f"{sum(1 for r in ok_w if r.get('presented_order'))}/{len(ok_w)}",
               "distinct_values": len({round(float(c[d]), 1) for c in c_w for d in DIMS}),
               "errors": sorted({str(r.get("status"))[:160] for r in r_w if r.get("status") != "ok"})}
        if readout:
            s_mat["every_leaf_once_per_emotion"] = all(
                sorted(c["leaf_id"] for c in c_mat if c["emotion"] == e) == sorted(inst.ids) for e in emos)
        summ = {"matrix": s_mat, "retest": s_ret, "weights": s_w,
                "retest_cells_are_the_shared_set": all(sorted(c["leaf_id"] for c in c_ret if c["emotion"] == e)
                                                       == sorted(retest_set(e, inst.ids)) for e in emos) if c_ret else False,
                "failed_attempts": {k2: n for (mk, k2), n in ERRS.items() if mk == m["key"]},
                "retries": eng.RETRIES.get(m["key"], 0)}
        report[m["key"]] = {"summary": summ, "rows": {"matrix": r_mat, "retest": r_ret, "weights": r_w}}
        for name, cells in (("cells", c_mat), ("retest_cells", c_ret), ("weights", c_w)):
            if cells:
                pd.DataFrame(cells).to_csv(SMOKE / f"{name}_{m['key']}.csv", index=False)
        print(json.dumps(summ))
    prof: dict = {"_batching": {"max_batch_size": int(CFG["max_batch_size"]), "n_batches": nb,
                                "instrument_hash": inst.hash, "sensitivity_hash": sens.hash,
                                "sensitivity_max_batch_size": sens.max_batch}}
    task_of = {f"{TASK}_smoke": "matrix", f"{TASK_RETEST}_smoke": "retest", f"{TASK_SENS}_smoke": "sensitivity"}
    for row in SPEND.table():
        task = task_of.get(row["task"])
        if task is None:
            continue
        s = sent.get((row["model"], task)) or {}
        scale = row["calls"] / max(1, s.get("calls_sent", row["calls"]))      # retries resend the same prompts
        prof.setdefault(row["model"], {})[task] = {
            **{k2: row[k2] for k2 in ("calls", "prompt", "completion", "reasoning", "usd")},
            "items": s.get("items", 0) * scale, "prompt_chars": s.get("prompt_chars", 0) * scale}
    (SMOKE / "token_profile.json").write_text(json.dumps(prof, indent=2))
    (SMOKE / f"smoke_report_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(
        {"spend_usd": round(SPEND.total, 6), "cap_usd": max_usd, "instrument_hash": inst.hash,
         "sensitivity_hash": sens.hash, "definitions_missing": inst.missing, "family_mismatch": inst.family_mismatch,
         "by_task": SPEND.table(), "models": report}, indent=2, default=_py))
    if inst.missing:
        print(f"note: {len(inst.missing)} leaves had no definition in this smoke test (labels only)")
    print(f"smoke spend USD {SPEND.total:.4f}")


# ── full run ─────────────────────────────────────────────────────────────────

def run(max_usd: float, only: str | None, reserve_usd: float, parts: str | None = None) -> None:
    inst = Instrument(require_definitions=True)
    sens = SensitivityInstrument(inst)
    pl = plan(write=True, quiet=True)                  # live prices; stops when the plan exceeds the cap
    OUT.mkdir(parents=True, exist_ok=True)
    SPEND.load_ledger(OUT / "spend_ledger.jsonl")
    # the smoke tests count towards the stage cap, and the benchmark reservation is kept
    approved = min(max_usd, float(CFG["cap_usd"])) - smoke_spent() - float(pl["benchmark"]["reservation_usd_with_margin"])
    cap, acct = eng.account_cap(approved, reserve_usd)
    SPEND.cap = cap
    emotions = emotions_list()
    if len(emotions) != int(CFG["emotions"]):
        raise SystemExit(f"{len(emotions)} emotions in the lexicon, expected {CFG['emotions']}")
    models = _models(only)
    jobs = build_jobs(models, emotions, inst, sens, parts)
    for j in jobs:
        j.load()
    dash = eng.Dashboard(models, jobs, approved, reserve_usd, acct, title=TITLE, out_dir=OUT)
    if SPEND.over():
        dash.render(final=True)
        print("Nothing started: the cap (approved cap minus smoke tests and the benchmark reservation, account balance "
              "minus the reserve, key limit) is reached.")
        return
    eng.execute(jobs, dash, eng.make_pools(models, int(CFG.get("workers", 24))))
    rep = assemble_outputs(jobs, inst, sens, emotions)
    dash.render(final=True)
    meta = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "spend_usd_all_runs": round(SPEND.total, 4),
            "spend_usd_this_run": round(SPEND.total - SPEND.prior, 4), "cap_usd": round(cap, 4), "stopped": STOP_WHY[0],
            "instrument_hash": inst.hash, "sensitivity_hash": sens.hash, "parts_requested": _parts(parts),
            "parts": {f"{j.m['key']}/{j.slug}": {"done": len(j.done), "of": len(j.items), "failed": len(j.failed)} for j in jobs},
            "failed_attempts": {f"{k}/{kind}": n for (k, kind), n in sorted(ERRS.items())},
            "by_task": SPEND.table(), "assembled": rep}
    (OUT / f"run_metadata_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(meta, indent=2, default=_py))
    left = [f"{j.m['key']}/{j.slug}" for j in jobs if not j.complete]
    print("\nAll parts complete." if not left else f"\nIncomplete parts ({len(left)}): " + ", ".join(left)
          + "\nRerun the same command to resume them.")


def assemble_only(only: str | None, parts: str | None = None) -> None:
    """Rebuild every output file from the caches; no requests."""
    inst = Instrument(require_definitions=False)
    sens = SensitivityInstrument(inst)
    emotions = emotions_list()
    jobs = build_jobs(_models(only), emotions, inst, sens, parts)
    for j in jobs:
        j.load()
        print(f"{j.m['key']:9s} {j.name:22s} {len(j.done):>6,}/{len(j.items):<6,} {'complete' if j.complete else ''}")
    for r in assemble_outputs(jobs, inst, sens, emotions):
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
    print(f"leaf stage with margin USD {pl['planned_usd_with_margin']:.2f} (prices of {pl['checked_utc']}); run spend so far "
          f"USD {spent:.2f}; still needed USD {need:.2f} (the benchmark parts are paid by their own steps)")
    print("ENOUGH: the run can complete within the room" if room >= need else
          f"TOP UP: add at least USD {need - room:.2f} (the run stops at the reserve and resumes after a top-up)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["plan", "balance", "smoke", "run", "assemble"])
    ap.add_argument("--max-usd", type=float, default=None,
                    help="hard cap over all runs of this stage, benchmark reservation included (required for smoke and run)")
    ap.add_argument("--reserve-usd", type=float, default=None, help="keep this amount on the OpenRouter account")
    ap.add_argument("--only", default="", help="comma-separated model keys")
    ap.add_argument("--parts", default="", help="comma-separated parts: " + ",".join(PARTS) + " (default: " + ",".join(DEFAULT_PARTS) + ")")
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
        assemble_only(a.only or None, a.parts or None)
        return
    if a.max_usd is None:
        raise SystemExit("--max-usd is required for paid parts")
    if a.part == "smoke":
        smoke(a.max_usd, reserve, a.only or None)
    else:
        run(a.max_usd, a.only or None, reserve, a.parts or None)


if __name__ == "__main__":
    main()
