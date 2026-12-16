"""Stage 23.3 - criterion validity of the leaf-level ECBSS against the human benchmark (planned, not run).

    python3 src/reliability/11_leaf_criterion_validity.py map --dry-run [--show 3] [--save]   # prompts and cost; no network
    python3 src/reliability/11_leaf_criterion_validity.py map --max-usd 5 --reserve-usd 2.70 --key-file <env file>
    python3 src/reliability/11_leaf_criterion_validity.py freeze [--adjudications FILE] [--force]   # no calls
    python3 src/reliability/11_leaf_criterion_validity.py analyse [--allow-pending] [--n-perm N] [--cv loso|K]
    python3 src/reliability/11_leaf_criterion_validity.py synthetic [--reps 100]

Configuration: src/reliability/settings/leaf_rescore.yaml, section criterion_validity. Outputs:
src/review_stages/23_leaf_rescore/criterion_validity/.

map       Blinded coding of every benchmark contrast (07_effects_harmonised.csv) onto the units of
          the instrument: the emotion terms among the 239 that the manipulation instantiates, the
          comparison side (neutral, a lower level of the same state, or other emotion terms), and the
          leaf biases of the configured taxonomy that the outcome measures, each side with weights that sum to 1.
          Two independent coders: DeepSeek V4.1 Flash and Claude Haiku 5.5 of src/reliability/settings/full_rescore.yaml. The
          coder sees the manipulation, the induction, the comparison, the outcome, the bias pole and
          the design; never g, the direction, a statistic, the sample size, the title, the authors,
          the year or the DOI. Per-call cache, spend ledger, cap and account reserve of the shared
          engine (src/reliability/_rescore_engine.py). --dry-run builds the prompts and estimates the
          cost from token counts calibrated on the Stage 23 smoke test, without any network call.
freeze    No calls. The weighted union of the two coders, agreement statistics, the list of
          disagreements for human adjudication, adjudications applied when given, and the frozen
          mapping with its SHA-256. Mapping and freezing never read g or any matrix.
analyse   No calls. Multilevel meta-regression of g on the leaf-level prediction with known sampling
          variances and crossed, multiple-membership random intercepts for study, leaf, family and
          emotion term: REML (ML for likelihood-ratio tests), models M0 to M3, pseudo-R2,
          Satterthwaite and Knapp-Hartung-type inference, study-level permutation tests, profile
          likelihood intervals for the variance components and leave-one-study-out cross-validation,
          for the five-model mean matrix (and per-model matrices when criterion_validity.analysis.matrix_sets
          names them), beside the resolution-preserved forecasts.
synthetic Simulates matrices, mappings and contrasts with known coefficients and variance components,
          runs analyse on them and checks recovery.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import linalg, optimize, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))

import _rescore_engine as eng  # noqa: E402
from _rescore_engine import SPEND, STOP_WHY, _py  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


m09 = _load("leaf_rescore_cv", "src/reliability/09_leaf_rescore.py")    # taxonomy, definitions, lexicon

CFG = yaml.safe_load((ROOT / "src/reliability/settings/leaf_rescore.yaml").read_text())
CV = CFG["criterion_validity"]
FULL = yaml.safe_load((ROOT / "src/reliability/settings/full_rescore.yaml").read_text())
TASK = "leaf_mapping"
TITLE = "STAGE 23.3  BLINDED MAPPING OF THE BENCHMARK CONTRASTS"
LOG2PI = math.log(2 * math.pi)
NEUTRAL, LOWER = "NEUTRAL", "LOWER_LEVEL"
TOKENS = (NEUTRAL, LOWER)
LOG_MIN, LOG_MAX = math.log(1e-8), math.log(50.0)
BOUNDARY = 1e-6                     # a variance component below this is reported as 0 (at the boundary)


def P(name: str) -> Path:
    """A configured path (criterion_validity.paths), absolute."""
    p = Path(CV["paths"][name])
    return p if p.is_absolute() else ROOT / p


OUT = P("out_dir")
MAP = OUT / "mapping"


# ── blinded mapping instrument ───────────────────────────────────────────────

# The only fields of a contrast the coder sees. Everything else (g, var_g, the direction, the
# statistic, the sample, author, year, DOI, record id, the Stage 18 emotion block and family) is
# never passed to the prompt builder.
BLIND_FIELDS = ("emotion_construct", "induction", "comparison", "bias_construct", "bias_pole", "design")

# Same glosses as Stage 18.9 (src/meta_analysis/09_elicit_resolution_preserved.py).
INDUCTION_GLOSS = {
    "film": "an emotional film clip",
    "imagery": "a guided imagery or mental simulation task",
    "recall": "autobiographical recall of an emotional episode",
    "music": "a musical mood induction",
    "vignette": "an emotionally framed vignette or scenario",
    "task": "an affective picture, prime or laboratory task",
    "stress_protocol": "an acute laboratory stress protocol",
    "social": "a social exclusion or interpersonal manipulation",
    "feedback": "false or evaluative performance feedback",
    "natural": "a naturally occurring event or setting",
    "measured": "measured rather than manipulated (self-reported state, trait or clinical status)",
    "scenario": "an experimentally framed decision scenario",
    "mixed": "a combination of induction procedures",
}
DESIGN_GLOSS = {
    "between": "between-subjects, participants randomised or assigned to separate conditions",
    "within": "within-subjects, each participant contributing to every condition",
    "correlational": "correlational, the affective state measured and related to the outcome",
    "quasi": "quasi-experimental, pre-existing non-randomised groups",
}

SYSTEM_TEMPLATE = """You code the constructs of published studies in affective science and in judgment and decision
making onto two fixed vocabularies: a lexicon of {n_terms} emotion terms and a taxonomy of {n_leaves} cognitive
biases. From a short description of one contrast you code (1) the emotional state that was manipulated or
measured, (2) the condition it was compared with, and (3) the cognitive bias that the outcome measures. You
are not told the result of the study and you are not asked to predict it. Code only what the description
says was manipulated and measured.

EMOTION LEXICON (use the terms exactly as written):
{terms}

BIAS TAXONOMY (code the leaf id before the parenthesis; families and clusters are headings for orientation):
{leaves}

CODING RULES
1. Emotional state. Choose 1 to {max_terms} lexicon terms that together describe the state the manipulation
   induced or the measure captured. Give each a weight; the weights sum to 1 and give the share of the state
   each term represents. Use one term when one term fits. For a broad state (for example negative mood or
   stress), use the few terms that describe it best.
2. Comparison. Choose its kind.
   "neutral": a neutral, control, baseline or no-emotion condition. Give no terms.
   "emotion": a different, named emotional state (for example sad mood against happy mood, or calm against
   anxious). Give 1 to {max_terms} lexicon terms with weights that sum to 1.
   "lower_level": a lower level or the absence of the same state (for example lower anxiety, low trait
   anxiety, non-anxious controls). Give no terms.
3. Bias. Choose 1 to {max_leaves} leaf ids whose definitions match the response tendency the outcome measures,
   read together with its bias-consistent pole. Give each a weight; the weights sum to 1 and the leaf that
   fits best carries the largest weight. Add a second or third leaf only when the outcome measures several
   biases at once or when two leaves fit equally well.
4. Confidence. Rate your confidence in the state coding and in the bias coding from 1 (guess) to 5 (certain).
5. Note. One sentence of at most 25 words for a human checker, naming any ambiguity.

Respond with valid JSON only:
{{
  "emotion": [{{"term": "<lexicon term>", "weight": <number>}}],
  "comparison": {{"kind": "neutral" | "emotion" | "lower_level", "terms": [{{"term": "<lexicon term>", "weight": <number>}}]}},
  "leaves": [{{"leaf_id": "<leaf id>", "weight": <number>}}],
  "confidence": {{"emotion": <1 to 5>, "bias": <1 to 5>}},
  "note": "<one sentence>"
}}"""

USER_TEMPLATE = """Code this contrast.

State manipulated or measured: {emotion_construct}
How the state was established: {induction}
Comparison condition: {comparison}
Outcome measured: {bias_construct}
Bias-consistent pole of the outcome: {bias_pole}
Design: {design}"""


def _readable(key: str) -> str:
    s = key.replace("_", " ").strip()
    return s[:1].upper() + s[1:]


TERM_ALIASES = {"sad": "unhappy", "sadness": "unhappy", "depressed": "dejected", "irritable": "irritated",
                "fear": "afraid", "anger": "angry", "happiness": "happy", "disgust": "disgusted",
                "anxiety": "anxious", "stress": "stressed"}


class Codebook:
    """The two vocabularies and the system prompt (identical for every contrast). `hash` covers the
    system prompt and the user template and is part of every cache id."""

    def __init__(self) -> None:
        inst = m09.Instrument(require_definitions=False)
        self.leaves = list(inst.ids)
        self.meta = inst.meta
        self.fam_of = {lf: inst.meta[lf]["family"] for lf in self.leaves}
        self.families = list(dict.fromkeys(self.fam_of.values()))
        self.terms = list(m09.emotions_list())
        self.term_index = {t.lower(): t for t in self.terms}
        # Fixed aliases for common state words that are not lexicon terms, each mapped to its closest
        # lexicon term; applied identically to both coders and recorded with the mapping. A state with
        # no close lexicon term (for example boredom) is left unmapped and its contrast is not scored.
        for alias, term in TERM_ALIASES.items():
            if term.lower() in self.term_index and alias not in self.term_index:
                self.term_index[alias] = self.term_index[term.lower()]
        self.leaf_index = {lf.lower(): lf for lf in self.leaves}
        mp = CV["mapping"]
        self.max_terms, self.max_leaves = int(mp["max_emotion_terms"]), int(mp["max_leaves"])
        lines, cur_f, cur_c = [], None, None
        for lf in self.leaves:
            x = inst.meta[lf]
            if x["family"] != cur_f:
                lines.append(("" if cur_f is None else "\n") + f"Family: {_readable(x['family'])}")
                cur_f, cur_c = x["family"], None
            if x["cluster"] != cur_c:
                lines.append(f"  Cluster: {_readable(x['cluster'])}")
                cur_c = x["cluster"]
            lines.append(f"    {lf} ({x['label']})" + (f": {x['definition']}" if x["definition"] else ""))
        self.system = SYSTEM_TEMPLATE.format(n_terms=len(self.terms), n_leaves=len(self.leaves),
                                             terms=", ".join(self.terms), leaves="\n".join(lines),
                                             max_terms=self.max_terms, max_leaves=self.max_leaves)
        self.hash = hashlib.sha1(json.dumps([self.system, USER_TEMPLATE]).encode()).hexdigest()[:10]


def blind_view(row) -> dict:
    """The whitelisted construct description of one contrast; nothing else reaches the prompt."""
    return {f: ("" if pd.isna(row[f]) else str(row[f]).strip()) for f in BLIND_FIELDS}


def user_prompt(row) -> str:
    b = blind_view(row)
    return USER_TEMPLATE.format(emotion_construct=b["emotion_construct"] or "not stated",
                                induction=INDUCTION_GLOSS.get(b["induction"], b["induction"] or "not stated"),
                                comparison=b["comparison"] or "not stated",
                                bias_construct=b["bias_construct"] or "not stated",
                                bias_pole=b["bias_pole"] or "not stated",
                                design=DESIGN_GLOSS.get(b["design"], b["design"] or "not stated"))


def desc_digest(row) -> str:
    """Digest of the blinded description, stored with the frozen mapping and checked by analyse."""
    return hashlib.sha1("|".join(blind_view(row).values()).encode()).hexdigest()[:12]


def load_contrasts(path: Path | None = None) -> pd.DataFrame:
    """Contrasts for the mapping step: identifiers, the blinded fields and the Stage 18 family (a
    diagnostic only, never shown). g, variances and bibliographic fields are not loaded."""
    path = path or P("effects_file")
    keep = ["record_id", "study_key", "bias_family", *BLIND_FIELDS]
    df = pd.read_csv(path, usecols=lambda c: c in keep).reset_index(drop=True)
    df = df.drop(columns=["contrast_id"], errors="ignore")
    df.insert(0, "contrast_id", df.index.astype(int))
    return df


# ── answers: parse and validate ──────────────────────────────────────────────

def _weights(items, index: dict[str, str], key: str, what: str, max_n: int) -> dict[str, float]:
    if not isinstance(items, list) or not items:
        raise ValueError(f"parse: no {what}")
    out: dict[str, float] = {}
    for e in items:
        if not isinstance(e, dict) or key not in e:
            raise ValueError(f"parse: malformed {what} entry")
        name = index.get(str(e[key]).strip().lower())
        if name is None:
            raise ValueError(f"vocabulary: unknown {what} {str(e[key])[:60]!r}")
        w = float(e.get("weight", 1.0))
        if not math.isfinite(w) or w <= 0:
            raise ValueError(f"parse: {what} weight must be positive")
        out[name] = out.get(name, 0.0) + w
    if len(out) > max_n:
        raise ValueError(f"count: {len(out)} {what} entries, at most {max_n}")
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def parse_mapping(obj: dict, cb: Codebook) -> dict:
    """A coder answer -> {emotion, comparison_kind, comparison, leaves, confidence, note}, weights
    normalised to 1 per side. Unknown terms or leaf ids raise (the call is retried)."""
    if not isinstance(obj, dict):
        raise ValueError("parse: not an object")
    emo = _weights(obj.get("emotion"), cb.term_index, "term", "emotion term", cb.max_terms)
    comp = obj.get("comparison") or {}
    kind = str(comp.get("kind", "")).strip().lower().replace(" ", "_").replace("-", "_")
    if kind not in ("neutral", "emotion", "lower_level"):
        raise ValueError(f"parse: comparison kind {kind!r}")
    if kind == "emotion":
        cw = _weights(comp.get("terms"), cb.term_index, "term", "comparison term", cb.max_terms)
    else:
        cw = {NEUTRAL if kind == "neutral" else LOWER: 1.0}
    leaves = _weights(obj.get("leaves"), cb.leaf_index, "leaf_id", "leaf", cb.max_leaves)
    conf = obj.get("confidence") or {}

    def _c(x):
        try:
            v = int(round(float(x)))
            return v if 1 <= v <= 5 else None
        except (TypeError, ValueError):
            return None
    return {"emotion": emo, "comparison_kind": kind, "comparison": cw, "leaves": leaves,
            "confidence_emotion": _c(conf.get("emotion")), "confidence_bias": _c(conf.get("bias")),
            "note": str(obj.get("note") or "")[:300]}


def fmt_w(d: dict[str, float]) -> str:
    return "|".join(f"{k}:{v:.3f}" for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))


def parse_w(s: str, valid: set[str]) -> dict[str, float]:
    """'a:0.7|b:0.3' -> normalised weights; names must be in `valid`."""
    out: dict[str, float] = {}
    for part in str(s).split("|"):
        part = part.strip()
        if not part:
            continue
        name, _, w = part.partition(":")
        name = name.strip()
        if name not in valid:
            raise ValueError(f"unknown name {name!r}")
        out[name] = out.get(name, 0.0) + (float(w) if w.strip() else 1.0)
    if not out or any(v <= 0 for v in out.values()):
        raise ValueError(f"no positive weights in {s!r}")
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


# ── cost estimate ────────────────────────────────────────────────────────────

DEFAULT_CHARS_PER_TOKEN = 3.6


def chars_per_token() -> dict[str, dict]:
    """Characters per prompt token per model, measured on the Stage 23 smoke test
    (09_leaf_rescore.token_calibration: the smoke prompts are rebuilt exactly, or their characters are
    stored with the profile, and divided by the prompt tokens that OpenRouter billed). Local files only."""
    try:
        return m09.chars_per_token()
    except (SystemExit, FileNotFoundError, KeyError, ValueError):
        return {}


def coder_models(only: str | None = None) -> list[dict]:
    """The two coders: model, endpoint and price ceiling from src/reliability/settings/full_rescore.yaml."""
    full = {m["key"]: m for m in FULL["models"]}
    keys = [k for k in (only or "").split(",") if k]
    out = []
    for c in CV["mapping"]["coders"]:
        if keys and c["key"] not in keys:
            continue
        fm = full[c["key"]]
        out.append({"key": c["key"], "label": fm["label"], "model": fm["model"], "developer": fm["developer"],
                    "endpoint": fm[c.get("endpoint_from", "forecasts")]["endpoint"],
                    "temperature": c.get("temperature"), "reasoning": c.get("reasoning"),
                    "max_tokens": int(c.get("max_tokens", 700)), "workers": {"scoring": int(c.get("workers", 16))}})
    return out


def cost_plan(cb: Codebook, con: pd.DataFrame, coders: list[dict], live: bool = False) -> dict:
    """Calls, tokens and USD per coder. Prompt tokens from the characters of every prompt and the
    measured characters per token; completion tokens from the configuration; prices from the
    configured ceilings, or the live endpoint prices when live=True (free, but a network request)."""
    mp = CV["mapping"]
    cpt = chars_per_token()
    users = [user_prompt(r) for _, r in con.iterrows()]
    chars = np.array([len(cb.system) + len(u) for u in users], float)
    rows = []
    for m in coders:
        c = cpt.get(m["key"])
        ratio = c["chars_per_token"] if c else DEFAULT_CHARS_PER_TOKEN
        p_tok = chars / ratio + 10.0                       # role markers and template overhead
        c_tok = float(mp["completion_tokens"])
        ep = m["endpoint"]
        price = {"prompt_usd_m": float(ep["prompt_usd_m"]), "completion_usd_m": float(ep["completion_usd_m"]),
                 "source": "configured ceiling"}
        if live:
            lv = eng.match_endpoint(eng.live_endpoints(m["model"]), ep)
            if lv:
                price = {"prompt_usd_m": lv["prompt_usd_m"], "completion_usd_m": lv["completion_usd_m"],
                         "source": "live " + lv["tag"]}
        usd = (p_tok.sum() * price["prompt_usd_m"] + len(users) * c_tok * price["completion_usd_m"]) / 1e6
        rows.append({"coder": m["key"], "label": m["label"], "calls": len(users),
                     "chars_per_token": round(ratio, 3),
                     "token_calibration": "Stage 23 smoke test" if c else "default (no smoke profile)",
                     "prompt_tokens_per_call": round(float(p_tok.mean())), "completion_tokens_per_call": int(c_tok),
                     "prompt_tokens_total": int(p_tok.sum()), **price, "usd": usd,
                     "usd_with_margin": usd * (1 + float(mp["margin"]))})
    tot = sum(r["usd"] for r in rows)
    tot_m = sum(r["usd_with_margin"] for r in rows)
    return {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "codebook_hash": cb.hash,
            "system_prompt_chars": len(cb.system), "contrasts": len(users), "by_coder": rows,
            "usd": tot, "usd_with_margin": tot_m, "cap_usd": float(mp["cap_usd"]),
            "within_cap": tot_m <= float(mp["cap_usd"])}


def print_plan(plan: dict) -> None:
    print(f"{'coder':10s} {'calls':>6s} {'prompt tok/call':>16s} {'compl tok/call':>15s} {'USD':>8s} {'with margin':>12s}  price")
    for r in plan["by_coder"]:
        print(f"{r['coder']:10s} {r['calls']:>6,} {r['prompt_tokens_per_call']:>16,} {r['completion_tokens_per_call']:>15,} "
              f"{r['usd']:>8.3f} {r['usd_with_margin']:>12.3f}  {r['prompt_usd_m']:.3f}/{r['completion_usd_m']:.3f} per M "
              f"({r['source']}; {r['chars_per_token']} chars per token, {r['token_calibration']})")
    print(f"TOTAL USD {plan['usd']:.3f} (with {int(100 * CV['mapping']['margin'])}% margin {plan['usd_with_margin']:.3f}); "
          f"cap USD {plan['cap_usd']:.2f}")


# ── map: two blinded coders through the shared engine ────────────────────────

def _noop(job: eng.Job) -> None:
    """Coder outputs are written by freeze, not per job."""


def _items(cb: Codebook, con: pd.DataFrame) -> list[tuple[str, tuple]]:
    items = []
    for _, r in con.iterrows():
        u = user_prompt(r)
        dig = hashlib.sha1(f"{cb.hash}|{u}".encode()).hexdigest()[:10]
        items.append((f"c{int(r['contrast_id']):04d}|{dig}", (int(r["contrast_id"]), u)))
    return items


def code_contrast(m: dict, cb: Codebook, x: tuple) -> dict:
    cid, user = x

    def once() -> dict:
        body = eng.call(m, TASK, m["endpoint"], cb.system, user, max_tokens=m["max_tokens"],
                        temperature=m["temperature"], reasoning=m["reasoning"])
        mp = parse_mapping(eng._json(body), cb)
        return {"contrast_id": cid, "status": "ok", "mapping": mp, "provider": body.get("provider"),
                "generation_id": body.get("id"), "content": eng._content(body)[:4000]}
    r = eng.retry(once, key=m["key"])
    return r if r.get("status") == "ok" else {"contrast_id": cid, **r}


def build_jobs(cb: Codebook, con: pd.DataFrame, coders: list[dict]) -> list[eng.Job]:
    items = _items(cb, con)
    return [eng.Job(m, f"mapping {m['key']}", "mapping", items, lambda x, m=m: code_contrast(m, cb, x), 1,
                    "scoring", _noop, MAP / m["key"] / "coder.csv", cache_root=MAP) for m in coders]


def map_contrasts(dry_run: bool, max_usd: float | None = None, reserve_usd: float | None = None,
                  only: str | None = None, show: int = 3, save: bool = False) -> dict:
    """Dry run: build every prompt, print the system prompt (head and rules), `show` user prompts and
    the cost estimate; no request of any kind. Real run: live prices, cap and reserve, two coders in
    parallel with per-call cache, then freeze."""
    cb = Codebook()
    con = load_contrasts()
    coders = coder_models(only)
    if dry_run:
        plan = cost_plan(cb, con, coders, live=False)
        lines = cb.system.splitlines()
        rules = next(i for i, x in enumerate(lines) if x.startswith("CODING RULES"))
        print("=" * 100 + "\nSYSTEM PROMPT (identical for every contrast; "
              f"{len(cb.system):,} characters, codebook hash {cb.hash})\n" + "=" * 100)
        print("\n".join(lines[:14] + [f"    ... {rules - 24} more codebook lines ..."] + lines[rules - 10:]))
        for i, (_, r) in enumerate(con.head(show).iterrows()):
            print("=" * 100 + f"\nUSER PROMPT, contrast {int(r['contrast_id'])}\n" + "=" * 100)
            print(user_prompt(r))
        print("=" * 100)
        print_plan(plan)
        if save:
            d = MAP / "dry_run"
            d.mkdir(parents=True, exist_ok=True)
            (d / "system_prompt.txt").write_text(cb.system + "\n")
            with (d / "user_prompts.jsonl").open("w") as fh:
                for _, r in con.iterrows():
                    fh.write(json.dumps({"contrast_id": int(r["contrast_id"]), "user": user_prompt(r)}) + "\n")
            (d / "cost_plan.json").write_text(json.dumps(plan, indent=2, default=_py))
            print(f"saved to {d}")
        return plan
    mp = CV["mapping"]
    reserve = float(mp["reserve_usd"]) if reserve_usd is None else reserve_usd
    if max_usd is None:
        raise SystemExit("--max-usd is required for the paid mapping run")
    plan = cost_plan(cb, con, coders, live=True)
    print_plan(plan)
    if not plan["within_cap"] or plan["usd_with_margin"] > max_usd:
        raise SystemExit(f"MAPPING PLAN EXCEEDS THE CAP: USD {plan['usd_with_margin']:.2f} with margin > "
                         f"cap USD {min(max_usd, plan['cap_usd']):.2f}")
    MAP.mkdir(parents=True, exist_ok=True)
    SPEND.load_ledger(MAP / "spend_ledger.jsonl")
    approved = min(max_usd, float(mp["cap_usd"]))
    cap, acct = eng.account_cap(approved, reserve)
    SPEND.cap = cap
    jobs = build_jobs(cb, con, coders)
    for j in jobs:
        j.load()
    dash = eng.Dashboard(coders, jobs, approved, reserve, acct, title=TITLE, out_dir=MAP)
    if SPEND.over():
        dash.render(final=True)
        print("Nothing started: the cap (approved cap, account balance minus the reserve, key limit) is reached.")
        return plan
    eng.execute(jobs, dash, eng.make_pools(coders, 16))
    dash.render(final=True)
    meta = {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "codebook_hash": cb.hash,
            "spend_usd_all_runs": round(SPEND.total, 4), "spend_usd_this_run": round(SPEND.total - SPEND.prior, 4),
            "cap_usd": round(cap, 4), "stopped": STOP_WHY[0], "plan": plan,
            "parts": {j.m["key"]: {"done": len(j.done), "of": len(j.items), "failed": len(j.failed)} for j in jobs}}
    (MAP / f"run_metadata_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(meta, indent=2, default=_py))
    if all(j.complete for j in jobs):
        freeze()
    else:
        print("Incomplete: rerun the same command to resume (cached contrasts are not requested again), "
              "or run freeze to use what there is.")
    return plan


# ── freeze: union, agreement, adjudication, frozen mapping with hash ─────────

def overlap(a: dict, b: dict) -> float:
    """Weighted overlap of two weight vectors that each sum to 1: 1 identical, 0 disjoint."""
    return float(sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in set(a) | set(b)))


def family_weights(leaves: dict, fam_of: dict) -> dict:
    out: dict[str, float] = {}
    for lf, w in leaves.items():
        out[fam_of[lf]] = out.get(fam_of[lf], 0.0) + w
    return out


def modal(d: dict) -> str:
    return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def cohen_kappa(a: list, b: list) -> float:
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return float("nan")
    cats = set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def overlap_kappa(A: list[dict], B: list[dict]) -> dict:
    """Chance-corrected weighted overlap: (observed - expected) / (1 - expected), the expected
    overlap being the mean over all non-matching pairs (coder A on contrast i, coder B on j)."""
    n = len(A)
    if n < 2:
        return {"observed": float("nan"), "expected": float("nan"), "kappa": float("nan")}
    obs = float(np.mean([overlap(a, b) for a, b in zip(A, B)]))
    tot = sum(overlap(A[i], B[j]) for i in range(n) for j in range(n) if i != j)
    exp = tot / (n * (n - 1))
    return {"observed": obs, "expected": float(exp), "kappa": float((obs - exp) / (1 - exp)) if exp < 1 else float("nan")}


def union(maps: list[dict]) -> dict:
    """Weighted union of several coders' weight vectors: the mean (still sums to 1)."""
    out: dict[str, float] = {}
    for d in maps:
        for k, v in d.items():
            out[k] = out.get(k, 0.0) + v / len(maps)
    return out


def coder_results(cb: Codebook, con: pd.DataFrame, coders: list[dict]) -> dict[str, dict[int, dict]]:
    """Parsed mappings per coder from the per-call caches (current codebook and prompts only)."""
    out = {}
    for j in build_jobs(cb, con, coders):
        j.load()
        out[j.m["key"]] = {int(r["contrast_id"]): r["mapping"] for r in j.rows() if r.get("status") == "ok"}
    return out


def _canonical(records: list[dict]) -> list[dict]:
    def r6(d):
        return {k: round(float(v), 6) for k, v in sorted(d.items())}
    return [{"contrast_id": int(r["contrast_id"]), "record_id": str(r["record_id"]), "study_key": str(r["study_key"]),
             "desc_sha1": r["desc_sha1"], "source": r["source"], "emotion": r6(r["emotion"]),
             "comparison": r6(r["comparison"]), "leaves": r6(r["leaves"])}
            for r in sorted(records, key=lambda r: int(r["contrast_id"]))]


def mapping_hash(contrasts: list[dict]) -> str:
    return hashlib.sha256(json.dumps(contrasts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_frozen(records: list[dict], meta: dict, path: Path, force: bool = False) -> str:
    """mapping_frozen.json (with the hash), a readable CSV and a .sha256 sidecar. An existing frozen
    mapping is never overwritten without force."""
    if path.exists() and not force:
        raise SystemExit(f"{path} exists and is frozen; pass --force to refreeze (this changes its hash)")
    payload = _canonical(records)
    h = mapping_hash(payload)
    doc = {**meta, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_contrasts": len(payload),
           "sha256": h, "contrasts": payload}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=_py))
    pd.DataFrame([{"contrast_id": r["contrast_id"], "record_id": r["record_id"], "study_key": r["study_key"],
                   "source": r["source"], "emotion": fmt_w(r["emotion"]), "comparison": fmt_w(r["comparison"]),
                   "leaves": fmt_w(r["leaves"]), "desc_sha1": r["desc_sha1"]} for r in payload]
                 ).to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".sha256").write_text(f"{h}  {path.name}\n")
    return h


def load_frozen(path: Path) -> tuple[pd.DataFrame, dict]:
    """The frozen mapping, after checking its hash against the content and the sidecar."""
    if not path.exists():
        raise SystemExit(f"no frozen mapping at {path}: run map (and freeze) first")
    doc = json.loads(path.read_text())
    h = mapping_hash(doc["contrasts"])
    side = path.with_suffix(".sha256")
    if h != doc.get("sha256") or (side.exists() and side.read_text().split()[0] != h):
        raise SystemExit(f"{path.name}: the content does not match its SHA-256; the frozen mapping was edited")
    df = pd.DataFrame(doc["contrasts"])
    return df, {k: v for k, v in doc.items() if k != "contrasts"}


def freeze(adjudications: str | Path | None = None, force: bool = False, coders: list[dict] | None = None,
           got: dict[str, dict[int, dict]] | None = None, con: pd.DataFrame | None = None,
           cb: Codebook | None = None, frozen_path: Path | None = None) -> dict:
    """Union of the coders, agreement, the adjudication list, adjudications applied, frozen mapping."""
    cb = cb or Codebook()
    con = load_contrasts() if con is None else con
    coders = coders or coder_models()
    got = coder_results(cb, con, coders) if got is None else got
    keys = [m["key"] for m in coders if m["key"] in got]
    thr = float(CV["mapping"]["disagreement_threshold"])
    adj_path = Path(adjudications) if adjudications else P("adjudications_file")
    adj = pd.read_csv(adj_path, dtype=str).fillna("") if adj_path.exists() else pd.DataFrame()
    adj_by = {int(r["contrast_id"]): r for _, r in adj.iterrows()} if len(adj) else {}
    terms_ok, leaves_ok = set(cb.terms), set(cb.leaves)
    records, rows_dis, per = [], [], []
    for _, r in con.iterrows():
        cid = int(r["contrast_id"])
        have = {k: got[k][cid] for k in keys if cid in got[k]}
        rec = {"contrast_id": cid, "record_id": r["record_id"], "study_key": r["study_key"], "desc_sha1": desc_digest(r)}
        ov = {}
        if len(have) == 0:
            rec.update(source="missing", emotion={}, comparison={}, leaves={})
        else:
            ms = list(have.values())
            rec.update(emotion=union([m["emotion"] for m in ms]), comparison=union([m["comparison"] for m in ms]),
                       leaves=union([m["leaves"] for m in ms]))
            if len(have) == 1:
                rec["source"] = "single_coder:" + next(iter(have))
            else:
                a, b = ms[0], ms[1]
                ov = {"emotion": overlap(a["emotion"], b["emotion"]), "comparison": overlap(a["comparison"], b["comparison"]),
                      "leaves": overlap(a["leaves"], b["leaves"]),
                      "family": overlap(family_weights(a["leaves"], cb.fam_of), family_weights(b["leaves"], cb.fam_of))}
                rec["source"] = "agreed" if min(ov.values()) > 1 - 1e-9 else "union"
                per.append({"contrast_id": cid, **{f"overlap_{k}": v for k, v in ov.items()},
                            "kind_agree": a["comparison_kind"] == b["comparison_kind"]})
        a_ = adj_by.get(cid)
        if a_ is not None and any(str(a_.get(c, "")).strip() for c in ("adj_emotion", "adj_comparison", "adj_leaves")):
            try:
                if str(a_.get("adj_emotion", "")).strip():
                    rec["emotion"] = parse_w(a_["adj_emotion"], terms_ok)
                if str(a_.get("adj_comparison", "")).strip():
                    rec["comparison"] = parse_w(a_["adj_comparison"], terms_ok | set(TOKENS))
                if str(a_.get("adj_leaves", "")).strip():
                    rec["leaves"] = parse_w(a_["adj_leaves"], leaves_ok)
            except ValueError as exc:
                raise SystemExit(f"adjudication of contrast {cid}: {exc}") from exc
            rec["source"] = "adjudicated"
        records.append(rec)
        needs = rec["source"] in ("missing",) or rec["source"].startswith("single_coder") or \
            (ov and (min(ov["emotion"], ov["leaves"], ov["family"], ov["comparison"]) < thr))
        if needs and rec["source"] != "adjudicated":
            row = {"contrast_id": cid, "record_id": r["record_id"], **blind_view(r)}
            for k in keys:
                m = have.get(k)
                row.update({f"{k}_emotion": fmt_w(m["emotion"]) if m else "", f"{k}_comparison": fmt_w(m["comparison"]) if m else "",
                            f"{k}_leaves": fmt_w(m["leaves"]) if m else "", f"{k}_note": m["note"] if m else "failed"})
            row.update({"union_emotion": fmt_w(rec["emotion"]), "union_comparison": fmt_w(rec["comparison"]),
                        "union_leaves": fmt_w(rec["leaves"]), **{f"overlap_{k}": round(v, 3) for k, v in ov.items()},
                        "adj_emotion": "", "adj_comparison": "", "adj_leaves": "", "adj_note": ""})
            rows_dis.append(row)
    both = [c for c in con["contrast_id"].astype(int) if all(c in got[k] for k in keys)] if len(keys) >= 2 else []
    agr: dict = {"coders": keys, "codebook_hash": cb.hash, "n_contrasts": int(len(con)), "n_both_coders": len(both),
                 "n_single_coder": sum(1 for x in records if x["source"].startswith("single_coder")),
                 "n_missing": sum(1 for x in records if x["source"] == "missing"),
                 "n_adjudicated": sum(1 for x in records if x["source"] == "adjudicated"),
                 "n_for_adjudication": len(rows_dis), "disagreement_threshold": thr}
    if len(keys) >= 2 and both:
        ka, kb = keys[0], keys[1]
        A = [got[ka][c] for c in both]
        B = [got[kb][c] for c in both]
        sides = {"leaves": ([a["leaves"] for a in A], [b["leaves"] for b in B]),
                 "family": ([family_weights(a["leaves"], cb.fam_of) for a in A],
                            [family_weights(b["leaves"], cb.fam_of) for b in B]),
                 "emotion": ([a["emotion"] for a in A], [b["emotion"] for b in B]),
                 "comparison": ([a["comparison"] for a in A], [b["comparison"] for b in B])}
        for s, (xa, xb) in sides.items():
            ok = overlap_kappa(xa, xb)
            agr[s] = {"mean_weighted_overlap": ok["observed"], "chance_overlap": ok["expected"],
                      "overlap_kappa": ok["kappa"],
                      "share_identical": float(np.mean([overlap(a, b) > 1 - 1e-9 for a, b in zip(xa, xb)])),
                      "modal_agreement": float(np.mean([modal(a) == modal(b) for a, b in zip(xa, xb)])),
                      "modal_cohen_kappa": cohen_kappa([modal(a) for a in xa], [modal(b) for b in xb])}
        agr["comparison_kind_kappa"] = cohen_kappa([a["comparison_kind"] for a in A], [b["comparison_kind"] for b in B])
    # diagnostic: the mapped modal family against the family the Stage 18 extraction assigned
    fam18 = dict(zip(con["contrast_id"].astype(int), con["bias_family"]))
    agr["modal_family_equals_stage18_family"] = {
        **{k: float(np.mean([modal(family_weights(m["leaves"], cb.fam_of)) == fam18[c] for c, m in got[k].items()]))
           for k in keys if got[k]},
        "frozen": float(np.mean([modal(family_weights(x["leaves"], cb.fam_of)) == fam18[x["contrast_id"]]
                                 for x in records if x["leaves"]])) if any(x["leaves"] for x in records) else None}
    MAP.mkdir(parents=True, exist_ok=True)
    for k in keys:
        pd.DataFrame([{"contrast_id": c, "emotion": fmt_w(m["emotion"]), "comparison_kind": m["comparison_kind"],
                       "comparison": fmt_w(m["comparison"]), "leaves": fmt_w(m["leaves"]),
                       "confidence_emotion": m["confidence_emotion"], "confidence_bias": m["confidence_bias"],
                       "note": m["note"]} for c, m in sorted(got[k].items())]).to_csv(MAP / f"coder_{k}.csv", index=False)
    pd.DataFrame(per).to_csv(MAP / "agreement_by_contrast.csv", index=False)
    pd.DataFrame(rows_dis).to_csv(MAP / "adjudication_disagreements.csv", index=False)
    (MAP / "agreement.json").write_text(json.dumps(agr, indent=2, default=_py))
    meta = {"coders": [{k2: m[k2] for k2 in ("key", "label", "model", "endpoint", "temperature")} for m in coders
                       if m["key"] in keys],
            "codebook_hash": cb.hash, "effects_file": str(P("effects_file").relative_to(ROOT))
            if P("effects_file").is_relative_to(ROOT) else str(P("effects_file")),
            "adjudications_file": str(adj_path) if len(adj_by) else None, "agreement": agr}
    h = write_frozen(records, meta, frozen_path or P("frozen_mapping"), force=force)
    print(f"frozen mapping: {len(records)} contrasts, sha256 {h[:16]}...; {len(rows_dis)} listed for adjudication in "
          f"{MAP / 'adjudication_disagreements.csv'}")
    return {"sha256": h, "agreement": agr, "n_for_adjudication": len(rows_dis)}


# ── multilevel meta-regression with known sampling variances ─────────────────

class MetaMM:
    """y_i = x_i'b + sum_k z_ik'u_k + e_i, u_k ~ N(0, tau2_k I), e_i ~ N(0, v_i), v_i known.

    Z_k may hold weights (multiple membership, Browne et al., 2001) and signed weights (an emotion
    side minus a comparison side). The marginal covariance is dense:
        V = diag(v) + sum_k tau2_k Z_k Z_k'.
    REML deviance: log|V| + log|X'V^-1 X| + r'V^-1 r + (n - p) log 2 pi, with r = y - X b_GLS;
    ML deviance: log|V| + r'V^-1 r + n log 2 pi. Optimised over log tau2_k with analytic gradients
    (d dev / d tau2_k = tr(P K_k) - r'V^-1 K_k V^-1 r, P = V^-1 - V^-1 X (X'V^-1 X)^-1 X'V^-1 for
    REML and V^-1 for ML), several starts, and a check of the boundary condition for every
    component estimated at zero."""

    def __init__(self, y, v, X, Z: dict[str, np.ndarray], xnames: list[str], K: dict | None = None) -> None:
        self.y, self.v = np.asarray(y, float), np.asarray(v, float)
        self.X = np.asarray(X, float).reshape(len(self.y), -1)
        self.n, self.p = self.X.shape
        self.xnames = list(xnames)
        self.Z = {k: np.asarray(z, float) for k, z in Z.items()}
        self.K = K if K is not None else {k: z @ z.T for k, z in self.Z.items()}
        self.comps = [k for k in self.Z if self.Z[k].shape[1] >= 2 and np.abs(self.K[k]).sum() > 0]

    def subset(self, idx: np.ndarray, X: np.ndarray | None = None, xnames: list[str] | None = None) -> "MetaMM":
        ix = np.ix_(idx, idx)
        Xs = (self.X if X is None else X)[idx]
        return MetaMM(self.y[idx], self.v[idx], Xs, {k: z[idx] for k, z in self.Z.items()},
                      xnames or self.xnames, {k: K[ix] for k, K in self.K.items()})

    def with_x(self, X: np.ndarray, xnames: list[str]) -> "MetaMM":
        return MetaMM(self.y, self.v, X, self.Z, xnames, self.K)

    def _eval(self, tau: dict[str, float], reml: bool) -> dict | None:
        n, p = self.n, self.p
        V = np.diag(self.v)
        for k in self.comps:
            if tau.get(k, 0.0) > 0:
                V = V + tau[k] * self.K[k]
        try:
            cf = linalg.cho_factor(V, lower=True, check_finite=False)
            Vi = linalg.cho_solve(cf, np.eye(n), check_finite=False)
            ViX = Vi @ self.X
            cx = linalg.cho_factor(self.X.T @ ViX, check_finite=False)
        except (linalg.LinAlgError, ValueError):
            return None
        C = linalg.cho_solve(cx, np.eye(p), check_finite=False)
        beta = C @ (ViX.T @ self.y)
        r = self.y - self.X @ beta
        Vir = Vi @ r
        q = float(r @ Vir)
        dev = 2.0 * float(np.log(np.diag(cf[0])).sum()) + q + (n - p if reml else n) * LOG2PI
        if reml:
            dev += 2.0 * float(np.log(np.diag(cx[0])).sum())
        return {"Vi": Vi, "ViX": ViX, "C": C, "beta": beta, "r": r, "Vir": Vir, "q": q, "dev": dev}

    def _P(self, e: dict, reml: bool) -> np.ndarray:
        return e["Vi"] - e["ViX"] @ e["C"] @ e["ViX"].T if reml else e["Vi"]

    def _grad(self, e: dict, reml: bool, comps: list[str]) -> np.ndarray:
        Pm = self._P(e, reml)
        return np.array([float(np.sum(Pm * self.K[k]) - e["Vir"] @ self.K[k] @ e["Vir"]) for k in comps])

    def fit(self, reml: bool = True, fixed: dict | None = None, start: dict | None = None, quick: bool = False) -> dict:
        fixed = dict(fixed or {})
        free = [k for k in self.comps if k not in fixed]

        def tau_of(theta) -> dict:
            t = {k: fixed[k] for k in self.comps if k in fixed}
            t.update({k: math.exp(th) for k, th in zip(free, theta)})
            return t

        def f(theta):
            e = self._eval(tau_of(theta), reml)
            if e is None:
                return 1e300, np.zeros(len(free))
            return e["dev"], self._grad(e, reml, free) * np.exp(theta)

        opts = {"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500}
        bounds = [(LOG_MIN, LOG_MAX)] * len(free)

        def from_start(s: dict | None, default: float) -> np.ndarray:
            return np.array([math.log(min(max((s or {}).get(k, default) or default, 1e-6), 10.0)) for k in free])
        if free:
            starts = [from_start(start, 0.01)] if quick else \
                [x for x in ([from_start(start, 0.01)] if start else []) + [np.full(len(free), math.log(v0))
                                                                             for v0 in (0.01, 0.1, 0.001)]]
            best = None
            for x0 in starts:
                r = optimize.minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options=opts)
                if best is None or r.fun < best.fun:
                    best = r
            th = np.array(best.x, float)
            for _ in range(3):                   # a component at zero whose derivative there is negative
                e = self._eval(tau_of(th), reml)
                g = self._grad(e, reml, free)
                moved = False
                for i, _k in enumerate(free):
                    if th[i] <= LOG_MIN + 1e-3 and g[i] < -1e-8:
                        x0 = th.copy()
                        x0[i] = math.log(0.01)
                        r = optimize.minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options=opts)
                        if r.fun < best.fun - 1e-9:
                            best, th, moved = r, np.array(r.x, float), True
                if not moved:
                    break
            converged = bool(best.success)
        else:
            th, converged = np.array([]), True
        tau = tau_of(th)
        tau = {k: (0.0 if (k not in fixed and v < BOUNDARY) else float(v)) for k, v in tau.items()}
        e = self._eval(tau, reml)
        return {"reml": reml, "tau2": tau, "fixed": fixed, "beta": e["beta"], "C": e["C"], "dev": e["dev"],
                "q": e["q"], "n": self.n, "p": self.p, "xnames": self.xnames, "converged": converged, "_e": e,
                "n_free": len(free)}

    def satterthwaite(self, fit: dict) -> np.ndarray:
        """Satterthwaite degrees of freedom per coefficient, with the REML expected information for
        the positive variance components (components at zero are held fixed)."""
        e, C = fit["_e"], fit["C"]
        pos = [k for k in self.comps if fit["tau2"].get(k, 0.0) > 0 and k not in fit["fixed"]]
        if not pos:
            return np.full(self.p, np.inf)
        Pm = self._P(e, True)
        PK = {k: Pm @ self.K[k] for k in pos}
        info = 0.5 * np.array([[float(np.sum(PK[a] * PK[b].T)) for b in pos] for a in pos])
        A = np.linalg.pinv(info)
        G = [C @ (e["ViX"].T @ self.K[k] @ e["ViX"]) @ C for k in pos]
        out = np.empty(self.p)
        for j in range(self.p):
            g = np.array([Gk[j, j] for Gk in G])
            den = float(g @ A @ g)
            out[j] = 2 * C[j, j] ** 2 / den if den > 0 else np.inf
        return np.minimum(out, self.n - self.p)

    def inference(self, fit: dict) -> dict:
        """Per coefficient: model-based SE with z; Satterthwaite t; Knapp-Hartung-type SE (residual
        scale s2 = r'V^-1 r / (n - p), truncated at 1, t with n - p df)."""
        se = np.sqrt(np.clip(np.diag(fit["C"]), 0, None))
        df = self.satterthwaite(fit) if fit["reml"] else np.full(self.p, np.inf)
        s2 = fit["q"] / max(self.n - self.p, 1)
        se_kh = se * math.sqrt(max(1.0, s2))
        dkh = max(self.n - self.p, 1)
        out = {}
        for j, nm in enumerate(self.xnames):
            b = float(fit["beta"][j])
            tq = stats.t.ppf(0.975, df[j]) if np.isfinite(df[j]) else 1.959964
            out[nm] = {"estimate": b, "se": float(se[j]), "z": b / se[j] if se[j] > 0 else float("nan"),
                       "p_z": float(2 * stats.norm.sf(abs(b / se[j]))) if se[j] > 0 else float("nan"),
                       "df_satterthwaite": float(df[j]),
                       "p_satterthwaite": float(2 * stats.t.sf(abs(b / se[j]), df[j])) if se[j] > 0 else float("nan"),
                       "ci95_satterthwaite": [b - tq * se[j], b + tq * se[j]],
                       "se_kh": float(se_kh[j]), "df_kh": int(dkh),
                       "p_kh": float(2 * stats.t.sf(abs(b / se_kh[j]), dkh)) if se_kh[j] > 0 else float("nan"),
                       "ci95_kh": [b - stats.t.ppf(0.975, dkh) * se_kh[j], b + stats.t.ppf(0.975, dkh) * se_kh[j]]}
        return {"terms": out, "kh_s2": float(s2)}

    def profile_ci(self, fit: dict, k: str, level: float = 0.95) -> list[float]:
        """Profile-likelihood interval for tau2_k (REML): every tau2 whose profiled deviance is within
        the chi-square(1) quantile of the minimum, the other components re-optimised at each point."""
        crit = stats.chi2.ppf(level, 1)
        start = dict(fit["tau2"])

        def g(logt: float) -> float:
            return self.fit(reml=fit["reml"], fixed={k: math.exp(logt)}, start=start, quick=True)["dev"] - fit["dev"] - crit

        t_hat = fit["tau2"][k]
        lo_log = math.log(max(t_hat, 1e-7))
        d0 = self.fit(reml=fit["reml"], fixed={k: 0.0}, start=start, quick=True)["dev"] - fit["dev"] - crit
        lower = 0.0 if d0 <= 0 or t_hat <= 0 else math.exp(optimize.brentq(g, math.log(1e-9), lo_log, xtol=1e-4))
        hi = max(t_hat, 1e-4) * 4
        while g(math.log(hi)) < 0 and hi < 50:
            hi *= 4
        upper = math.exp(optimize.brentq(g, lo_log, math.log(hi), xtol=1e-4)) if g(math.log(hi)) > 0 else float("inf")
        return [lower, upper]

    def blups(self, fit: dict) -> dict[str, np.ndarray]:
        Vir = fit["_e"]["Vir"]
        return {k: fit["tau2"].get(k, 0.0) * (self.Z[k].T @ Vir) for k in self.comps}


# ── analyse: inputs ──────────────────────────────────────────────────────────

def load_effects(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).reset_index(drop=True)
    df = df.rename(columns={"contrast_id": "contrast_label"}) if "contrast_id" in df.columns else df
    df.insert(0, "contrast_id", df.index.astype(int))
    return df


def apply_corrections(eff: pd.DataFrame, path: Path, allow_pending: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    """Optional extraction corrections, applied before any fit: a CSV with record_id, contrast_id
    (blank = every contrast of the record), action (exclude, correct or pending), g, var_g, note.
    A pending row stops the analysis unless allow_pending: the extraction audit comes first."""
    log: list[dict] = []
    if path is None or not Path(path).exists():
        return eff, log
    cor = pd.read_csv(path, dtype=str).fillna("")
    eff = eff.copy()
    drop, pending = set(), []
    for _, c in cor.iterrows():
        action = c["action"].strip().lower()
        sel = eff["record_id"].astype(str) == c["record_id"].strip()
        if c.get("contrast_id", "").strip():
            sel &= eff["contrast_id"] == int(float(c["contrast_id"]))
        if not sel.any():
            raise SystemExit(f"corrections file: no contrast for record {c['record_id']} {c.get('contrast_id', '')}")
        ids = eff.loc[sel, "contrast_id"].astype(int).tolist()
        if action == "pending":
            pending.append(f"{c['record_id']} ({c.get('note', '')[:60]})")
            log.append({"record_id": c["record_id"], "contrast_ids": ids, "action": "pending", "note": c.get("note", "")})
            continue
        if action == "exclude":
            drop.update(ids)
        elif action == "correct":
            if not c["g"].strip():
                raise SystemExit(f"corrections file: action correct without g for record {c['record_id']}")
            eff.loc[sel, "g"] = float(c["g"])
            if c.get("var_g", "").strip():
                eff.loc[sel, "var_g"] = float(c["var_g"])
                eff.loc[sel, "se_g"] = math.sqrt(float(c["var_g"]))
        else:
            raise SystemExit(f"corrections file: unknown action {action!r} (exclude, correct or pending)")
        log.append({"record_id": c["record_id"], "contrast_ids": ids, "action": action,
                    "g": c.get("g", ""), "var_g": c.get("var_g", ""), "note": c.get("note", "")})
    if pending and not allow_pending:
        raise SystemExit("extraction audit not finished: pending rows in the corrections file ("
                         + "; ".join(pending) + "). Set each to exclude or correct, or pass --allow-pending.")
    return eff[~eff["contrast_id"].isin(drop)].reset_index(drop=True), log


MAIN_SET = "five_model_mean"


def matrix_sets(opts: dict | None = None) -> list[str]:
    """The matrix sets analysed: five_model_mean (main) and any model keys named in the configuration."""
    return list((opts or {}).get("matrix_sets") or CV["analysis"].get("matrix_sets") or [MAIN_SET])


def load_leaf_matrices(mat_dir: Path, s23_out: Path) -> dict[str, pd.DataFrame]:
    """Stage 23 leaf matrices: the five-model mean and each model's matrix. Read from the matrices
    written by 10_leaf_analysis.py (five_model_mean.csv, <model>.csv; the file names of the earlier
    design, consensus_mean_of_coders.csv and <model>_mean_of_administrations.csv, are still read), or
    rebuilt from the assembled outputs (each model's complete matrix of administration 1)."""
    out = {}
    keys = [m["key"] for m in m09.CFG["models"]]
    for name, files in [(MAIN_SET, ["five_model_mean.csv", "consensus_mean_of_coders.csv"])] + \
            [(k, [f"{k}.csv", f"{k}_mean_of_administrations.csv"]) for k in keys]:
        f = next((mat_dir / x for x in files if (mat_dir / x).exists()), None)
        if f is not None:
            out[name] = pd.read_csv(f, index_col=0)
    if out:
        return out
    mats = {}
    for k in keys:
        f = s23_out / k / "a1" / "ecbss_matrix.csv"
        if f.exists():
            mats[k] = pd.read_csv(f, index_col="emotion")
    out.update(mats)
    if mats and len(mats) == len(keys):
        out[MAIN_SET] = sum(mats.values()) / len(mats)
    return out


def load_family_matrices(s22_out: Path) -> dict[str, pd.DataFrame]:
    """Stage 22 family matrices: each model (mean of its administrations) and the five-model mean."""
    mats = {}
    for m in FULL["models"]:
        fs = sorted((s22_out / m["key"]).glob("a*/ecbss_direct.csv"))
        if fs:
            mats[m["key"]] = sum(pd.read_csv(f, index_col="emotion") for f in fs) / len(fs)
    out = dict(mats)
    if mats and len(mats) == len(FULL["models"]):
        out[MAIN_SET] = sum(mats.values()) / len(mats)
    return out


def load_forecasts(s18_dir: Path, s22_out: Path) -> pd.DataFrame:
    """Resolution-preserved per-contrast forecasts of g, by contrast id (row of 07_effects_harmonised):
    Stage 18.9 deliberative, mean of its administrations; and the Stage 22 five-model ensemble (each
    model the mean of its deliberative administrations)."""
    cols = {}

    def mean_runs(files):
        fr = []
        for f in files:
            d = pd.read_csv(f)
            d = d[d["status"] == "ok"]
            fr.append(d.set_index("row_index")["g_hat"].astype(float))
        return pd.concat(fr, axis=1).mean(axis=1) if fr else None
    s18 = mean_runs(sorted(Path(s18_dir).glob("09_resolution_preserved_deliberative_r*.csv")))
    if s18 is not None:
        cols["g_forecast_s18"] = s18
    per = [mean_runs(sorted((Path(s22_out) / m["key"]).glob("forecast_deliberative_r*.csv"))) for m in FULL["models"]]
    if per and all(x is not None for x in per):
        cols["g_forecast_panel"] = pd.concat(per, axis=1).mean(axis=1, skipna=False)
    df = pd.DataFrame(cols)
    df.index.name = "contrast_id"
    return df.reset_index()


def weight_matrices(rows: pd.DataFrame, terms: list[str], leaves: list[str], fams: list[str], fam_of: dict):
    """A: signed emotion weights (emotion side minus comparison side; NEUTRAL and LOWER_LEVEL carry
    no term), B: leaf weights, Fw: family weights (leaf weights summed by family)."""
    ti, li, fi = ({t: i for i, t in enumerate(x)} for x in (terms, leaves, fams))
    n = len(rows)
    A, B, Fw = np.zeros((n, len(terms))), np.zeros((n, len(leaves))), np.zeros((n, len(fams)))
    for i, r in enumerate(rows.itertuples()):
        se, sc, sl = sum(r.map_emotion.values()), sum(r.map_comparison.values()), sum(r.map_leaves.values())
        for t, w in r.map_emotion.items():
            A[i, ti[t]] += w / se
        for t, w in r.map_comparison.items():
            if t not in TOKENS:
                A[i, ti[t]] -= w / sc
        for lf, w in r.map_leaves.items():
            B[i, li[lf]] += w / sl
            Fw[i, fi[fam_of[lf]]] += w / sl
    return A, B, Fw


def compute_predictors(A, B, Fw, M: pd.DataFrame, F: pd.DataFrame, terms, leaves, fams, fam_of,
                       rows: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Per contrast, in units of `scale` ECBSS points:
    x_leaf    = sum_l w_l (sum_e w_e M[e, l] - sum_c w_c M[c, l])        (Stage 23 leaf matrix)
    x_fammean = the same with each leaf replaced by its family's leaf mean (Stage 23)
    x_dev     = x_leaf - x_fammean, the within-family leaf deviation d
    x_family = sum_f w_f (sum_e w_e F[e, f] - sum_c w_c F[c, f])        (Stage 22 family matrix)
    x_forced = the Stage 18.10 operationalisation: mean of F over the emotion block's lexicon terms,
               in the family the extraction assigned (no comparison side)."""
    Mv = M.reindex(index=terms, columns=leaves).values.astype(float)
    Fv = F.reindex(index=terms, columns=fams).values.astype(float)
    used_e = np.abs(A).sum(0) > 0
    if np.isnan(Mv[np.ix_(used_e, B.sum(0) > 0)]).any() or np.isnan(Fv[np.ix_(used_e, Fw.sum(0) > 0)]).any():
        raise SystemExit("a matrix lacks a cell that the mapping uses (incomplete Stage 22 or Stage 23 matrix)")
    Mv, Fv = np.nan_to_num(Mv), np.nan_to_num(Fv)
    fidx = np.array([fams.index(fam_of[lf]) for lf in leaves])
    Mbar = np.column_stack([Mv[:, fidx == j].mean(1) for j in range(len(fams))])
    x_leaf = ((A @ Mv) * B).sum(1) / scale
    fm = ((A @ Mbar[:, fidx]) * B).sum(1) / scale
    x_family = ((A @ Fv) * Fw).sum(1) / scale
    tset = set(terms)
    forced = []
    for r in rows.itertuples():
        mem = [m for m in str(getattr(r, "canonical_members", "")).split("|") if m in tset]
        fam = getattr(r, "bias_family", None)
        forced.append(float(F.loc[mem, fam].mean()) / scale if mem and fam in F.columns else np.nan)
    return pd.DataFrame({"x_family": x_family, "x_leaf": x_leaf, "x_fammean": fm, "x_dev": x_leaf - fm, "x_forced": forced},
                        index=rows.index)


def prepare(paths: dict, opts: dict) -> dict:
    """Everything analyse needs, aligned row by row: contrasts with g and var_g after corrections and
    the frozen mapping, the random-effect design, and the predictors per matrix set."""
    eff = load_effects(paths["effects_file"])
    eff, corr = apply_corrections(eff, paths["corrections_file"], bool(opts.get("allow_pending")))
    mp, mmeta = load_frozen(paths["frozen_mapping"])
    dig = {int(r["contrast_id"]): desc_digest(r) for _, r in eff.iterrows()}
    changed = [int(c) for c, d in zip(mp["contrast_id"], mp["desc_sha1"]) if int(c) in dig and dig[int(c)] != d]
    if changed:
        raise SystemExit(f"{len(changed)} contrast descriptions changed since the mapping was frozen "
                         f"(first: {changed[:5]}); remap or exclude them")
    mp = mp[(mp["leaves"].map(len) > 0) & (mp["emotion"].map(len) > 0)]
    mp = mp.rename(columns={"emotion": "map_emotion", "comparison": "map_comparison", "leaves": "map_leaves",
                            "source": "map_source"})
    rows = eff.merge(mp[["contrast_id", "map_emotion", "map_comparison", "map_leaves", "map_source"]],
                     on="contrast_id", how="inner")
    n_unmapped = int(len(eff) - len(rows))
    n_lower = int(sum(r.get(LOWER, 0.0) > 0.5 for r in rows["map_comparison"]))
    if opts.get("lower_level_comparison", "neutral") == "exclude":
        rows = rows[[r.get(LOWER, 0.0) <= 0.5 for r in rows["map_comparison"]]]
    if opts.get("agreed_only"):                        # sensitivity: no union of disagreeing codings
        rows = rows[rows["map_source"].isin(["agreed", "adjudicated"])]
    rows = rows[np.isfinite(rows["g"]) & np.isfinite(rows["var_g"]) & (rows["var_g"] > 0)].reset_index(drop=True)
    tax = m09.load_leaves(m09.taxonomy_path())
    leaves = [x["leaf_id"] for x in tax]
    fam_of = {x["leaf_id"]: x["family"] for x in tax}
    fams = list(dict.fromkeys(fam_of.values()))
    terms = list(m09.emotions_list())
    A, B, Fw = weight_matrices(rows, terms, leaves, fams, fam_of)
    scale = float(opts.get("x_scale", 1000))
    lm = load_leaf_matrices(paths["stage23_matrices"], paths["stage23_outputs"])
    fmx = load_family_matrices(paths["stage22_outputs"])
    sets = {s: compute_predictors(A, B, Fw, lm[s], fmx[s], terms, leaves, fams, fam_of, rows, scale)
            for s in matrix_sets(opts) if s in lm and s in fmx}
    if not sets:
        raise SystemExit("no Stage 23 leaf matrix with a matching Stage 22 family matrix: run Stage 23 (runbook steps 3 to 7) first")
    fc = load_forecasts(paths["forecasts_dir"], paths["panel_forecasts_dir"])
    rows = rows.merge(fc, on="contrast_id", how="left") if len(fc) else rows
    study = pd.factorize(rows["study_key"])[0]
    S = np.eye(int(study.max()) + 1)[study]
    Zall = {"study": S, "leaf": B[:, B.sum(0) > 0], "family": Fw[:, Fw.sum(0) > 0],
            "emotion": A[:, np.abs(A).sum(0) > 0]}
    Z = {k: Zall[k] for k in opts.get("random_effects", list(Zall))}
    K = {k: z @ z.T for k, z in Z.items()}
    return {"rows": rows, "sets": sets, "Z": Z, "K": K, "study": study, "corrections": corr,
            "mapping_meta": {k: mmeta.get(k) for k in ("sha256", "frozen_utc", "codebook_hash", "coders")},
            "n_unmapped": n_unmapped, "n_lower_level": n_lower,
            "levels": {k: int(z.shape[1]) for k, z in Z.items()},
            "k_per_leaf": (B > 0).sum(0)[B.sum(0) > 0].tolist()}


# ── analyse: models, tests, cross-validation ─────────────────────────────────

MODELS = {"M0": [], "M1": ["x_family"], "M2": ["x_leaf"], "M3": ["x_family", "x_dev"], "M3b": ["x_fammean", "x_dev"],
          "F": ["x_forced"]}
MODEL_LABEL = {"M0": "random effects only", "M1": "family prediction (Stage 22)", "M2": "leaf prediction (Stage 23)",
               "M3": "family prediction plus within-family leaf deviation", "M3b": "leaf prediction split into its "
               "family mean and within-family deviation", "F": "forcibly operationalised cell (Stage 18.10 mapping)",
               "RP18": "resolution-preserved forecast (Stage 18.9)", "RPpanel": "resolution-preserved forecast "
               "(Stage 22 five-model ensemble)"}
TESTED = {"M1": ("x_family", "M0"), "M2": ("x_leaf", "M0"), "M3": ("x_dev", "M1"), "F": ("x_forced", "M0"),
          "RP18": ("g_forecast_s18", "M0"), "RPpanel": ("g_forecast_panel", "M0")}
LR_PAIRS = [("M1", "M0"), ("M2", "M0"), ("M3", "M1"), ("M3", "M0"), ("M3b", "M2"), ("F", "M0"),
            ("RP18", "M0"), ("RPpanel", "M0")]


def design(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, list[str]]:
    return np.column_stack([np.ones(len(df))] + [df[c].values.astype(float) for c in cols]), ["intercept"] + cols


def study_groups(study: np.ndarray) -> dict[int, list[np.ndarray]]:
    by: dict[int, list[np.ndarray]] = {}
    for s in np.unique(study):
        idx = np.flatnonzero(study == s)
        by.setdefault(len(idx), []).append(idx)
    return by


def permute_studies(x: np.ndarray, groups: dict[int, list[np.ndarray]], rng) -> np.ndarray:
    """Study-level exchangeability: whole studies swap their predictions with studies of the same
    number of contrasts (the order of contrasts within a study is kept)."""
    out = x.copy()
    for _, idxs in groups.items():
        if len(idxs) < 2:
            continue
        perm = rng.permutation(len(idxs))
        for a, b in zip(idxs, perm):
            out[a] = x[idxs[b]]
    return out


def perm_test(mm_null: MetaMM, fit_null: dict, x: np.ndarray, groups, n_perm: int, rng) -> dict:
    """Permutation test of one added predictor. Statistic: its GLS z with V fixed at the reduced
    model's REML estimates (V does not depend on the tested predictor, so the statistic is computed
    identically under every permutation). The predictor's residual after a weighted regression on the
    reduced model's covariates is permuted across studies (Kennedy); with an intercept-only reduced
    model this is permuting the predictor itself."""
    tau = fit_null["tau2"]
    V = np.diag(mm_null.v) + sum(tau.get(k, 0.0) * mm_null.K[k] for k in mm_null.comps)
    L = linalg.cholesky(V, lower=True)
    yw = linalg.solve_triangular(L, mm_null.y, lower=True)
    Xn = mm_null.X
    Xnw = linalg.solve_triangular(L, Xn, lower=True)
    w = 1.0 / np.diag(V)
    bx = np.linalg.solve(Xn.T @ (Xn * w[:, None]), Xn.T @ (w * x))
    xhat, ex = Xn @ bx, x - Xn @ bx

    def z_of(xv):
        Xw = np.column_stack([Xnw, linalg.solve_triangular(L, xv, lower=True)])
        G = Xw.T @ Xw
        b = np.linalg.solve(G, Xw.T @ yw)
        cov = np.linalg.inv(G)
        return float(b[-1] / math.sqrt(cov[-1, -1]))
    z0 = z_of(x)
    null = np.array([z_of(xhat + permute_studies(ex, groups, rng)) for _ in range(n_perm)])
    return {"z_obs": z0, "p_two_sided": float((1 + (np.abs(null) >= abs(z0)).sum()) / (n_perm + 1)),
            "p_one_sided_positive": float((1 + (null >= z0).sum()) / (n_perm + 1)), "n_perm": int(n_perm),
            "scheme": "study-level, within strata of equal study size; residualised predictor (Kennedy)"}


def wstats(pred: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    w = w / w.sum()
    mp, my = (w * pred).sum(), (w * y).sum()
    cpy = (w * (pred - mp) * (y - my)).sum()
    vp, vy = (w * (pred - mp) ** 2).sum(), (w * (y - my) ** 2).sum()
    slope = cpy / vp if vp > 0 else float("nan")
    return {"r_w": float(cpy / math.sqrt(vp * vy)) if vp > 0 and vy > 0 else float("nan"),
            "calibration_slope": float(slope), "calibration_intercept": float(my - slope * mp),
            "mae_w": float((w * np.abs(y - pred)).sum()), "mse_w": float((w * (y - pred) ** 2).sum())}


def make_folds(study: np.ndarray, folds_spec, rng) -> list[np.ndarray]:
    """Folds of whole studies, drawn once and shared by every model compared on the same rows."""
    ustudies = np.unique(study)
    if folds_spec in ("loso", None, 0, "0"):
        return [np.array([s]) for s in ustudies]
    return np.array_split(rng.permutation(ustudies), int(folds_spec))


def cross_validate(mm: MetaMM, full_fit: dict, study: np.ndarray, folds: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Held-out predictions with folds made of whole studies: marginal (X b) and conditional (X b plus
    the BLUPs of the leaf, family and emotion intercepts learned from the other studies; the held-out
    study's own intercept is unknown and contributes 0). Variance components re-estimated per fold."""
    marg, cond = np.full(mm.n, np.nan), np.full(mm.n, np.nan)
    for fs in folds:
        te = np.flatnonzero(np.isin(study, fs))
        tr = np.setdiff1d(np.arange(mm.n), te)
        sub = mm.subset(tr)
        f = sub.fit(reml=True, start=full_fit["tau2"], quick=True)
        marg[te] = mm.X[te] @ f["beta"]
        u = sub.blups(f)
        cond[te] = marg[te] + sum(mm.Z[k][te] @ u[k] for k in sub.comps if k != "study")
    return {"marginal": marg, "conditional": cond}


def summarise_fit(mm: MetaMM, f_reml: dict, f_ml: dict, tau_m0: float | None) -> dict:
    inf = mm.inference(f_reml)
    tot = float(sum(f_reml["tau2"].values()))
    k_par = mm.p + f_ml["n_free"]
    return {"n": mm.n, "terms": inf["terms"], "kh_s2": inf["kh_s2"], "tau2": f_reml["tau2"], "tau2_total": tot,
            "pseudo_r2": (1 - tot / tau_m0) if tau_m0 else None, "neg2_reml": f_reml["dev"],
            "converged": bool(f_reml["converged"] and f_ml["converged"]),
            "ml": {"loglik": -0.5 * f_ml["dev"], "aic": f_ml["dev"] + 2 * k_par,
                   "bic": f_ml["dev"] + math.log(mm.n) * k_par, "tau2": f_ml["tau2"]}}


def fit_family(data: dict, preds: pd.DataFrame, opts: dict, rng, light: bool = False,
               model_names: list[str] | None = None, extra: dict | None = None) -> dict:
    """Fits a family of nested models on the same rows: REML and ML fits, inference, pseudo-R2
    against M0, LR tests, permutation tests, profile intervals, cross-validation."""
    rows = data["rows"]
    df = pd.concat([rows, preds], axis=1) if preds is not None else rows
    specs = {m: MODELS[m] for m in (model_names or MODELS)}
    specs.update(extra or {})
    need = sorted({c for cols in specs.values() for c in cols})
    ok = np.isfinite(df[need].astype(float)).all(axis=1).values if need else np.ones(len(df), bool)
    df = df[ok].reset_index(drop=True)
    idx = np.flatnonzero(ok)
    base = MetaMM(df["g"].values, df["var_g"].values, np.ones((len(df), 1)),
                  {k: z[idx] for k, z in data["Z"].items()}, ["intercept"],
                  {k: K[np.ix_(idx, idx)] for k, K in data["K"].items()})
    study = data["study"][idx]
    res: dict = {"n": int(len(df)), "n_studies": int(len(np.unique(study))), "models": {}, "lr_tests": []}
    fits, mms = {}, {}
    for name, cols in specs.items():
        X, xn = design(df, cols)
        mm = base.with_x(X, xn)
        start = fits.get("M0", (None,))[0]["tau2"] if "M0" in fits else None
        fr = mm.fit(reml=True, start=start)
        fl = mm.fit(reml=False, start=fr["tau2"])
        fits[name], mms[name] = (fr, fl), mm
    tau_m0 = float(sum(fits["M0"][0]["tau2"].values())) if "M0" in fits else None
    for name, mm in mms.items():
        s = summarise_fit(mm, fits[name][0], fits[name][1], tau_m0)
        s["label"] = MODEL_LABEL.get(name, name)
        s["predictors"] = specs[name]
        s["sd_predictors"] = {c: float(df[c].std()) for c in specs[name]}
        res["models"][name] = s
    for a, b in LR_PAIRS:
        if a in fits and b in fits:
            stat = fits[b][1]["dev"] - fits[a][1]["dev"]
            dfree = mms[a].p - mms[b].p
            if dfree > 0:
                res["lr_tests"].append({"model": a, "against": b, "chi2": float(stat), "df": int(dfree),
                                        "p": float(stats.chi2.sf(max(stat, 0.0), dfree))})
            else:
                res["lr_tests"].append({"model": a, "against": b, "delta_aic": float(
                    res["models"][a]["ml"]["aic"] - res["models"][b]["ml"]["aic"]), "df": 0, "note": "same number "
                    "of fixed effects: compare by AIC"})
    res["_fits"] = fits
    if light:
        return res
    groups = study_groups(study)
    for name, (term, null) in TESTED.items():
        if name in fits and null in fits:
            res["models"][name]["permutation"] = {"term": term, "reduced_model": null, **perm_test(
                mms[null], fits[null][0], df[term].values.astype(float), groups, int(opts["n_perm"]), rng)}
    for name in opts.get("profile_models", []):
        if name in fits:
            res["models"][name]["tau2_profile_ci95"] = {k: mms[name].profile_ci(fits[name][0], k)
                                                        for k in mms[name].comps}
    folds = make_folds(study, opts.get("cv", "loso"), rng)
    preds_cv = {name: cross_validate(mms[name], fits[name][0], study, folds) for name in mms}
    w = 1.0 / (df["var_g"].values + (tau_m0 or 0.0))
    y = df["g"].values
    cv = {}
    for name, pr in preds_cv.items():
        cv[name] = {mode: wstats(pr[mode], y, w) for mode in ("marginal", "conditional")}
    for name in cv:
        for mode in ("marginal", "conditional"):
            if "M0" in cv:
                cv[name][mode]["skill_vs_M0"] = 1 - cv[name][mode]["mse_w"] / cv["M0"][mode]["mse_w"]
    res["cv"] = {"folds": "leave one study out" if opts.get("cv", "loso") in ("loso", None, 0, "0")
                 else f"{opts['cv']} folds of whole studies", "weights": "1 / (var_g + tau2 total of M0)", "models": cv}
    res["_predictions"] = df[["contrast_id", "record_id", "study_key", "g", "var_g"] + need].assign(
        **{f"cv_{n}_{m}": preds_cv[n][m] for n in preds_cv for m in ("marginal", "conditional")})
    return res


def default_paths() -> dict:
    keys = ("effects_file", "forecasts_dir", "panel_forecasts_dir", "stage22_outputs", "stage23_matrices",
            "stage23_outputs", "frozen_mapping", "corrections_file", "figures_dir")
    return {k: P(k) for k in keys}


def analyse(paths: dict | None = None, opts: dict | None = None, out: Path | None = None, light: bool = False,
            data: dict | None = None, quiet: bool = False) -> dict:
    P_ = {**default_paths(), **(paths or {})}
    O = {**CV["analysis"], **(opts or {})}
    rng = np.random.default_rng(int(O.get("seed", CV["seed"])))
    data = data or prepare(P_, O)
    res: dict = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "mapping": data["mapping_meta"], "corrections": data["corrections"], "n_contrasts": int(len(data["rows"])),
                 "n_unmapped_or_excluded": data["n_unmapped"], "n_lower_level_comparison": data["n_lower_level"],
                 "lower_level_comparison": O.get("lower_level_comparison", "neutral"),
                 "agreed_only": bool(O.get("agreed_only")),
                 "random_effect_levels": data["levels"],
                 "k_per_leaf": {"median": float(np.median(data["k_per_leaf"])) if data["k_per_leaf"] else None,
                                "max": int(max(data["k_per_leaf"])) if data["k_per_leaf"] else None,
                                "share_with_one_contrast": float(np.mean(np.array(data["k_per_leaf"]) == 1))
                                if data["k_per_leaf"] else None},
                 "x_scale": O.get("x_scale", 1000), "sets": {}}
    for s, preds in data["sets"].items():
        res["sets"][s] = fit_family(data, preds, O, rng, light=light)
    fc = [c for c in ("g_forecast_s18", "g_forecast_panel") if c in data["rows"]]
    if fc and not light:
        extra = {("RP18" if c == "g_forecast_s18" else "RPpanel"): [c] for c in fc}
        res["forecasts"] = fit_family(data, None, O, rng, model_names=["M0"], extra=extra)
    if light:
        return res
    out = out or OUT / "analysis"
    res["figures"] = [str(f) for s, r in res["sets"].items()
                      for f in plot_criterion(r, s, Path(P_["figures_dir"]), float(O.get("x_scale", 1000)))]
    write_outputs(res, out)
    if not quiet:
        print((out / "results.md").read_text())
    return res


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def _ptab(p) -> str:
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "-"
    return "< .001" if p < 0.001 else f"{p:.3f}".replace("0.", ".", 1)


def _f(x, nd=3) -> str:
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def write_outputs(res: dict, out: Path) -> None:
    (out / "tables").mkdir(parents=True, exist_ok=True)
    fam = {**res["sets"], **({"forecasts": res["forecasts"]} if "forecasts" in res else {})}
    fe, vc, lr, cvr = [], [], [], []
    for s, r in fam.items():
        for name, m in r["models"].items():
            for t, tv in m["terms"].items():
                fe.append({"set": s, "model": name, "term": t, **{k: v for k, v in tv.items() if not isinstance(v, list)},
                           "ci_low_satt": tv["ci95_satterthwaite"][0], "ci_high_satt": tv["ci95_satterthwaite"][1],
                           "ci_low_kh": tv["ci95_kh"][0], "ci_high_kh": tv["ci95_kh"][1],
                           "perm_p": (m.get("permutation") or {}).get("p_two_sided") if t == (m.get("permutation") or {}).get("term") else None})
            for k, v in m["tau2"].items():
                ci = (m.get("tau2_profile_ci95") or {}).get(k, [None, None])
                vc.append({"set": s, "model": name, "component": k, "tau2": v, "profile_ci_low": ci[0], "profile_ci_high": ci[1]})
            for mode, cm in (r.get("cv") or {}).get("models", {}).get(name, {}).items():
                cvr.append({"set": s, "model": name, "prediction": mode, **cm})
        for t in r["lr_tests"]:
            lr.append({"set": s, **t})
    pd.DataFrame(fe).to_csv(out / "tables/fixed_effects.csv", index=False)
    pd.DataFrame(vc).to_csv(out / "tables/variance_components.csv", index=False)
    pd.DataFrame(lr).to_csv(out / "tables/lr_tests.csv", index=False)
    pd.DataFrame(cvr).to_csv(out / "tables/cross_validation.csv", index=False)
    pd.concat([r["_predictions"].assign(set=s) for s, r in fam.items() if "_predictions" in r]).to_csv(
        out / "tables/contrast_predictions.csv", index=False)
    (out / "criterion_results.json").write_text(json.dumps(_clean(res), indent=2, default=_py))
    (out / "results.md").write_text(results_md(res))


# ── figure: observed g against the family-level and the leaf-level prediction ─

# House style of src/analysis/visualizations_v2.py and visualizations_meta.py, reproduced here so that
# importing those modules (and their side effects) is not needed: serif type, bold upper-case panel
# letters, short left-aligned panel titles, no top or right spine, light grid, PDF and PNG at 300 dpi.
FIG_RC = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "serif"], "font.size": 9,
          "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
          "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
          "ytick.direction": "out", "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
          "mathtext.fontset": "stix"}
FIG_COLORS = {"M1": "#1a6fa3", "M2": "#c9651f", "M3": "#6a3d9a"}
GRID, INK = "#d9d9d9", "#1a1a1a"


def _fmt_p(p) -> str:
    if p is None or not np.isfinite(p):
        return "n.a."
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".", 1)


def plot_criterion(r: dict, set_name: str, out_dir: Path, x_scale: float) -> list[Path]:
    """One figure per matrix set, three panels. A: observed g against the family-level prediction
    (M1). B: against the leaf-level prediction (M2). C: the key test of M3, observed g minus the
    family part (b1 x_family) against the within-family leaf deviation d. Lines: the fixed part of
    the multilevel fit (a weighted fit with weights from V); bands: 95% confidence band of that
    fixed part (model-based covariance, Satterthwaite t). Marker area proportional to precision
    (1 / var_g)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    df, fits, models = r["_predictions"], r["_fits"], r["models"]
    if not all(m in fits for m in ("M1", "M2", "M3")):
        return []
    y = df["g"].values
    prec = 1.0 / df["var_g"].values
    size = np.maximum(70.0 * prec / prec.max(), 2.0)
    lr = {(t["model"], t["against"]): t for t in r["lr_tests"]}
    cv = (r.get("cv") or {}).get("models", {})
    unit = "ECBSS points / 1000" if float(x_scale) == 1000 else f"ECBSS points / {x_scale:g}"

    def band(ax, x, cols, fit, name, color, shift=None):
        C, b = fit["C"], fit["beta"]
        gx = np.linspace(np.nanmin(x), np.nanmax(x), 160)
        Xg = np.column_stack([np.ones_like(gx), gx]) if cols is None else cols(gx)
        mu = Xg @ (b if shift is None else b[shift])
        Cs = C if shift is None else C[np.ix_(shift, shift)]
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xg, Cs, Xg))
        term = TESTED[name][0]
        dfs = models[name]["terms"][term]["df_satterthwaite"]
        tq = stats.t.ppf(0.975, dfs) if np.isfinite(dfs) else 1.959964
        ax.fill_between(gx, mu - tq * se, mu + tq * se, color=color, alpha=0.14, lw=0, zorder=2)
        ax.plot(gx, mu, color=color, lw=2.0, zorder=6)

    def finish(ax, letter, title, xlabel, ylabel):
        ax.text(-0.16, 1.07, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left")
        ax.set_title(title, fontsize=9, loc="left", pad=6)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.axhline(0, color="#bbb", lw=0.5, zorder=1)
        ax.axvline(0, color="#bbb", lw=0.5, zorder=1)
        ax.grid(lw=0.4, color=GRID, zorder=0)
        ax.set_axisbelow(True)

    def annot(ax, name, term, against, cvname):
        t = models[name]["terms"][term]
        perm = (models[name].get("permutation") or {}).get("p_two_sided")
        lt = lr.get((name, against)) or {}
        cvm = (cv.get(cvname) or {}).get("marginal", {})
        pr2 = models[name]["pseudo_r2"]
        txt = (f"$b$ = {t['estimate']:.2f} [{t['ci95_satterthwaite'][0]:.2f}, {t['ci95_satterthwaite'][1]:.2f}]\n"
               f"LR against {against}: {_fmt_p(lt.get('p'))}; permutation {_fmt_p(perm)}\n"
               f"pseudo-$R^2$ = {'n.a.' if pr2 is None else format(pr2, '.2f')}; "
               f"held-out $r$ = {cvm.get('r_w', float('nan')):.2f}")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=7.2, ha="left", va="top", linespacing=1.35,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#b0b0b0", lw=0.5, alpha=0.92), zorder=8)

    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(FIG_RC):
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), gridspec_kw={"wspace": 0.36})
        ylim = (y.min() - 0.15, y.max() + 0.55 * (y.max() - y.min()) / 2)
        for ax, name, col, title, xl in (
                (axes[0], "M1", "x_family", "Family-level prediction (M1)", f"Family-level prediction, Stage 22 ({unit})"),
                (axes[1], "M2", "x_leaf", "Leaf-level prediction (M2)", f"Leaf-level prediction, Stage 23 ({unit})")):
            x = df[col].values
            ax.scatter(x, y, s=size, color=FIG_COLORS[name], alpha=0.5, ec="white", lw=0.3, zorder=4)
            band(ax, x, None, fits[name][0], name, FIG_COLORS[name])
            ax.set_ylim(*ylim)
            finish(ax, "A" if name == "M1" else "B", title, xl, "Observed Hedges' $g$")
            annot(ax, name, col, "M0", name)
        ax = axes[2]
        b = fits["M3"][0]["beta"]                       # intercept, x_family, x_dev (d)
        part = y - b[1] * df["x_family"].values
        d = df["x_dev"].values
        ax.scatter(d, part, s=size, color=FIG_COLORS["M3"], alpha=0.5, ec="white", lw=0.3, zorder=4)
        band(ax, d, None, fits["M3"][0], "M3", FIG_COLORS["M3"], shift=[0, 2])
        ax.set_ylim(part.min() - 0.15, part.max() + 0.55 * (part.max() - part.min()) / 2)
        finish(ax, "C", "Leaf deviation beyond the family (M3)",
               f"Within-family leaf deviation $d$, Stage 23 ({unit})", "Observed $g$ minus family part ($b_1 x_\\mathrm{family}$)")
        annot(ax, "M3", "x_dev", "M1", "M3")
        handles = [Line2D([], [], marker="o", ls="", color="#888", alpha=0.6, ms=ms, label=lab)
                   for ms, lab in ((3.0, "lower precision"), (7.5, "higher precision"))]
        handles.append(Line2D([], [], color="#555", lw=2.0, label="multilevel fit, fixed part; 95% band"))
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.4, frameon=False, bbox_to_anchor=(0.5, -0.06))
        paths = []
        for ext in ("pdf", "png"):
            p = out_dir / f"fig_leaf_criterion_{set_name}.{ext}"
            fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
            paths.append(p)
        plt.close(fig)
    return paths


def results_md(res: dict) -> str:
    mm = res.get("mapping") or {}
    L = ["# Stage 23.3: criterion validity at leaf level, results", "",
         f"Generated by `src/reliability/11_leaf_criterion_validity.py analyse`. Frozen mapping sha256 "
         f"`{str(mm.get('sha256'))[:16]}`, frozen {mm.get('frozen_utc')}. {res['n_contrasts']} contrasts analysed; "
         f"{res['n_unmapped_or_excluded']} unmapped or excluded by the corrections file; "
         f"{res['n_lower_level_comparison']} with a lower-level comparison (treated as "
         f"{res['lower_level_comparison']}). Random-effect levels: "
         + ", ".join(f"{k} {v}" for k, v in res["random_effect_levels"].items()) + f". Contrasts per mapped leaf: median "
         f"{_f(res['k_per_leaf']['median'], 0)}, maximum {res['k_per_leaf']['max']}, "
         f"{_f(100 * (res['k_per_leaf']['share_with_one_contrast'] or 0), 0)}% of leaves with one contrast.", "",
         f"Predictions in units of {res['x_scale']} ECBSS points (forecasts in g). b: the tested coefficient; CI: "
         "Satterthwaite 95%; KH: Knapp-Hartung-type 95% interval; perm: study-level permutation p (two-sided); LR: ML "
         "likelihood-ratio p against the reduced model; pseudo-R2: proportional reduction of the summed tau2 against M0; "
         "CV: held-out weighted r, calibration slope and skill (1 - MSE / MSE of M0), marginal predictions.", ""]
    fam = {**res["sets"], **({"forecasts": res["forecasts"]} if "forecasts" in res else {})}
    for s, r in fam.items():
        L += [f"## {s} ({r['n']} contrasts, {r['n_studies']} studies)", "",
              "| Model | b [CI] | KH | perm | LR | pseudo-R2 | AIC | CV r | CV slope | CV skill |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        lrp = {t["model"]: t for t in r["lr_tests"] if t["against"] == TESTED.get(t["model"], ("", ""))[1]}
        for name, m in r["models"].items():
            term = TESTED.get(name, (None,))[0]
            tv = m["terms"].get(term) if term else None
            cv = ((r.get("cv") or {}).get("models") or {}).get(name, {}).get("marginal", {})
            b = (f"{tv['estimate']:.3f} [{tv['ci95_satterthwaite'][0]:.3f}, {tv['ci95_satterthwaite'][1]:.3f}]"
                 if tv else "-")
            kh = f"[{tv['ci95_kh'][0]:.3f}, {tv['ci95_kh'][1]:.3f}]" if tv else "-"
            L.append(f"| {name}: {m['label']} | {b} | {kh} | {_ptab((m.get('permutation') or {}).get('p_two_sided'))} | "
                     f"{_ptab((lrp.get(name) or {}).get('p'))} | {_f(m['pseudo_r2'])} | {_f(m['ml']['aic'], 1)} | "
                     f"{_f(cv.get('r_w'))} | {_f(cv.get('calibration_slope'))} | {_f(cv.get('skill_vs_M0'))} |")
        if "M3" in r["models"]:
            t = r["models"]["M3"]["terms"]
            L += ["", f"Key test (M3 against M1): within-family leaf deviation d (x_dev), b = {_f(t['x_dev']['estimate'])} "
                  f"[{_f(t['x_dev']['ci95_satterthwaite'][0])}, {_f(t['x_dev']['ci95_satterthwaite'][1])}], family prediction b = "
                  f"{_f(t['x_family']['estimate'])}; LR p {_ptab((lrp.get('M3') or {}).get('p'))}; permutation p "
                  f"{_ptab((r['models']['M3'].get('permutation') or {}).get('p_two_sided'))}."]
        L += ["", "Variance components (REML): " + "; ".join(
            f"{name} " + ", ".join(f"{k} {v:.4f}" for k, v in m["tau2"].items()) for name, m in r["models"].items()), ""]
    return "\n".join(L) + "\n"


# ── synthetic: known structure, recovery ─────────────────────────────────────

def simulate_design(seed: int, n_studies: int = 298, n_contrasts: int = 316, n_leaf_pool: int = 90) -> dict:
    """Matrices, a mapping and contrast descriptions with the shape of the real benchmark: real
    emotion terms and leaves; 25 emotion blocks; 1 to 3 emotion terms per contrast; comparisons
    neutral, emotion or lower level; 1 to 3 leaves from a skewed pool of `n_leaf_pool` leaves, so most
    leaves carry one or two contrasts; some studies with two contrasts; var_g = 4 / n."""
    rng = np.random.default_rng(seed)
    tax = m09.load_leaves(m09.taxonomy_path())
    leaves = [x["leaf_id"] for x in tax]
    fam_of = {x["leaf_id"]: x["family"] for x in tax}
    fams = list(dict.fromkeys(fam_of.values()))
    terms = list(m09.emotions_list())
    E, L, Fn = len(terms), len(leaves), len(fams)
    a = rng.normal(size=(E, 3))
    bf = rng.normal(size=(Fn, 3)) / math.sqrt(3)
    cl = rng.normal(size=(L, 3)) / math.sqrt(3)
    fidx = np.array([fams.index(fam_of[lf]) for lf in leaves])
    Ftrue = 300 * a @ bf.T                                            # emotion x family
    D = 150 * a @ cl.T + rng.normal(0, 30, (E, L))                    # leaf-specific structure
    for j in range(Fn):
        D[:, fidx == j] -= D[:, fidx == j].mean(1, keepdims=True)     # family mean of the leaves = Ftrue
    M = Ftrue[:, fidx] + D
    mats = {"leaf_five_model_mean": pd.DataFrame(M, index=terms, columns=leaves),
            "leaf_one_model": pd.DataFrame(M + rng.normal(0, 60, (E, L)), index=terms, columns=leaves),
            "fam_true": pd.DataFrame(Ftrue, index=terms, columns=fams)}
    perm = rng.permutation(E)
    blocks = [list(np.array(terms)[perm[i::25]][:int(rng.integers(5, 12))]) for i in range(25)]
    pool = list(rng.choice(leaves, size=n_leaf_pool, replace=False))
    pw = 1.0 / np.arange(1, n_leaf_pool + 1) ** 0.8
    pw /= pw.sum()
    sizes = np.ones(n_studies, int)
    sizes[rng.choice(n_studies, n_contrasts - n_studies, replace=False)] = 2
    rows, mapping = [], []
    for s, sz in enumerate(sizes):
        for _ in range(sz):
            cid = len(rows)
            bi = int(rng.integers(25))
            ne = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
            et = list(rng.choice(blocks[bi], size=min(ne, len(blocks[bi])), replace=False))
            ew = rng.dirichlet(np.full(len(et), 2.0))
            u = rng.random()
            if u < 0.55:
                comp, kind = {NEUTRAL: 1.0}, "neutral"
            elif u < 0.70:
                ob = blocks[(bi + 1 + int(rng.integers(24))) % 25]
                ct = list(rng.choice(ob, size=min(int(rng.integers(1, 3)), len(ob)), replace=False))
                comp, kind = dict(zip(ct, rng.dirichlet(np.full(len(ct), 2.0)))), "emotion"
            else:
                comp, kind = {LOWER: 1.0}, "lower"
            nl = int(rng.choice([1, 2, 3], p=[0.7, 0.25, 0.05]))
            ll = list(rng.choice(pool, size=nl, replace=False, p=pw))
            lw = rng.dirichlet(np.full(nl, 2.0))
            n_i = int(rng.integers(30, 250))
            fam = fams[int(np.argmax([sum(w for lf, w in zip(ll, lw) if fam_of[lf] == f) for f in fams]))]
            rows.append({"record_id": f"SYN{s:04d}", "doi": f"10.0000/syn.{s}", "first_author": f"Author{s}",
                         "year": 2000 + s % 25, "study_key": f"syn-study-{s:04d}", "design": "between",
                         "induction": "task", "emotion_block": f"block{bi:02d}", "emotion_construct": f"state {cid}",
                         "comparison": {"neutral": "neutral", "emotion": "other state", "lower": "lower level"}[kind],
                         "bias_family": fam, "bias_construct": f"outcome {cid}", "bias_pole": f"more outcome {cid}",
                         "outcome_direction": 1, "canonical_members": "|".join(blocks[bi]), "n_analysis": n_i,
                         "var_g": 4.0 / n_i})
            mapping.append({"emotion": dict(zip(et, ew)), "comparison": comp, "leaves": dict(zip(ll, lw))})
    eff = pd.DataFrame(rows)
    eff["se_g"] = np.sqrt(eff["var_g"])
    eff["g"] = 0.0
    return {"eff": eff, "mapping": mapping, "mats": mats, "terms": terms, "leaves": leaves, "fams": fams,
            "fam_of": fam_of, "seed": seed}


def write_design(des: dict, base: Path, rng) -> dict:
    """Input files in the layout analyse reads: effects CSV, frozen mapping, Stage 23 matrices,
    Stage 22 family matrices (five models, DeepSeek V4.1 Flash with two administrations), Stage 18 forecasts."""
    base.mkdir(parents=True, exist_ok=True)
    eff = des["eff"].copy()
    eff.to_csv(base / "effects.csv", index=False)
    con = load_effects(base / "effects.csv")
    recs = [{"contrast_id": int(r["contrast_id"]), "record_id": r["record_id"], "study_key": r["study_key"],
             "desc_sha1": desc_digest(r), "source": "synthetic", **des["mapping"][i]} for i, (_, r) in enumerate(con.iterrows())]
    write_frozen(recs, {"coders": "synthetic truth", "codebook_hash": "synthetic"}, base / "mapping_frozen.json", force=True)
    md = base / "s23_matrices"
    md.mkdir(exist_ok=True)
    des["mats"]["leaf_five_model_mean"].rename_axis("emotion").to_csv(md / f"{MAIN_SET}.csv")
    des["mats"]["leaf_one_model"].rename_axis("emotion").to_csv(md / f"{m09.CFG['models'][0]['key']}.csv")
    Ft = des["mats"]["fam_true"]
    for m in FULL["models"]:
        for a in range(1, int(m.get("administrations", 1)) + 1):
            d = base / "s22" / m["key"] / f"a{a}"
            d.mkdir(parents=True, exist_ok=True)
            (Ft + rng.normal(0, 40, Ft.shape)).rename_axis("emotion").to_csv(d / "ecbss_direct.csv")
    (base / "s18").mkdir(exist_ok=True)
    return {"effects_file": base / "effects.csv", "frozen_mapping": base / "mapping_frozen.json",
            "stage23_matrices": md, "stage23_outputs": base / "none", "stage22_outputs": base / "s22",
            "forecasts_dir": base / "s18", "panel_forecasts_dir": base / "none",
            "corrections_file": base / "corrections.csv", "figures_dir": base.parent / "analysis" / "figures"}


def simulate_outcome(data: dict, truth: dict, rng) -> np.ndarray:
    """g = b0 + b_family x_family + b_d d + sum_k Z_k u_k + e, e ~ N(0, var_g), on the main set."""
    pr = data["sets"][MAIN_SET]
    y = truth["b0"] + truth["b_family"] * pr["x_family"].values + truth["b_d"] * pr["x_dev"].values
    for k, z in data["Z"].items():
        y = y + z @ rng.normal(0, math.sqrt(truth["tau2"].get(k, 0.0)), z.shape[1])
    return y + rng.normal(0, np.sqrt(data["rows"]["var_g"].values))


def with_y(data: dict, y: np.ndarray) -> dict:
    d = dict(data)
    d["rows"] = data["rows"].assign(g=y)
    return d


def synthetic(reps: int | None = None, seed: int | None = None, out: Path | None = None, full: bool = True,
              quiet: bool = False, cv=None, n_perm: int | None = None, truth: dict | None = None) -> dict:
    """One full analyse on a simulated benchmark, then `reps` replicate outcomes on the same design
    (fits only) to check bias, interval coverage, power for d and recovery of tau2."""
    sc = CV["synthetic"]
    reps = int(sc["reps"] if reps is None else reps)
    seed = int(CV["seed"] if seed is None else seed)
    truth = truth or sc["truth"]
    out = out or OUT / "synthetic"
    rng = np.random.default_rng(seed)
    des = simulate_design(seed)
    paths = write_design(des, out / "inputs", rng)
    opts = {**CV["analysis"], "cv": sc["cv"] if cv is None else cv, "n_perm": int(sc["n_perm"] if n_perm is None else n_perm),
            "profile_models": ["M3"]}
    data0 = prepare(paths, opts)
    y = simulate_outcome(data0, truth, rng)
    eff = des["eff"].assign(g=y)
    eff.to_csv(paths["effects_file"], index=False)
    fc = pd.DataFrame({"row_index": np.arange(len(y)), "g_hat": 0.6 * (y - rng.normal(0, np.sqrt(eff["var_g"]))) +
                       rng.normal(0, 0.15, len(y)), "status": "ok"})
    fc.to_csv(paths["forecasts_dir"] / "09_resolution_preserved_deliberative_r1.csv", index=False)
    res: dict = {"truth": truth, "seed": seed, "reps": reps}
    if full:
        r = analyse(paths, opts, out=out / "analysis", quiet=True)
        m3 = r["sets"][MAIN_SET]["models"]["M3"]
        res["full_run"] = {"b_family": m3["terms"]["x_family"], "b_d": m3["terms"]["x_dev"], "tau2": m3["tau2"],
                           "tau2_profile_ci95": m3.get("tau2_profile_ci95"),
                           "lr_M3_vs_M1": next(t for t in r["sets"][MAIN_SET]["lr_tests"] if t["model"] == "M3" and t["against"] == "M1"),
                           "cv_skill_M3": r["sets"][MAIN_SET]["cv"]["models"]["M3"]["marginal"]["skill_vs_M0"],
                           "cv_r_M3": r["sets"][MAIN_SET]["cv"]["models"]["M3"]["marginal"]["r_w"]}
    data = prepare(paths, opts)
    recs = []
    for i in range(reps):
        yi = simulate_outcome(data, truth, rng)
        r = analyse(None, opts, light=True, data=with_y({**data, "sets": {MAIN_SET: data["sets"][MAIN_SET]}}, yi))
        pr = r["sets"][MAIN_SET]
        m3 = pr["models"]["M3"]
        lr = next(t for t in pr["lr_tests"] if t["model"] == "M3" and t["against"] == "M1")
        recs.append({"rep": i, **{f"b_{k}": m3["terms"][t]["estimate"] for k, t in (("family", "x_family"), ("d", "x_dev"), ("0", "intercept"))},
                     **{f"se_{k}": m3["terms"][t]["se"] for k, t in (("family", "x_family"), ("d", "x_dev"))},
                     **{f"cover_{k}": m3["terms"][t]["ci95_satterthwaite"][0] <= truth[f"b_{k}"] <= m3["terms"][t]["ci95_satterthwaite"][1]
                        for k, t in (("family", "x_family"), ("d", "x_dev"))},
                     **{f"tau2_{k}": v for k, v in m3["tau2"].items()}, "lr_p_M3_vs_M1": lr["p"]})
    rec = pd.DataFrame(recs)
    summ = {}
    if reps:
        for k in ("family", "d"):
            summ[f"b_{k}"] = {"truth": truth[f"b_{k}"], "mean": float(rec[f"b_{k}"].mean()), "mcse": float(rec[f"b_{k}"].std() / math.sqrt(reps)),
                              "mean_model_se": float(rec[f"se_{k}"].mean()), "empirical_sd": float(rec[f"b_{k}"].std()),
                              "coverage_satterthwaite": float(rec[f"cover_{k}"].mean())}
        summ["tau2"] = {k: {"truth": truth["tau2"].get(k, 0.0), "mean": float(rec[f"tau2_{k}"].mean()),
                            "median": float(rec[f"tau2_{k}"].median())} for k in data["Z"] if f"tau2_{k}" in rec}
        summ["power_d_lr_0_05"] = float((rec["lr_p_M3_vs_M1"] < 0.05).mean())
        checks = {
            "b_family_unbiased": abs(summ["b_family"]["mean"] - truth["b_family"]) < max(3 * summ["b_family"]["mcse"], 0.03),
            "b_d_unbiased": abs(summ["b_d"]["mean"] - truth["b_d"]) < max(3 * summ["b_d"]["mcse"], 0.05),
            "coverage_b_family": summ["b_family"]["coverage_satterthwaite"] >= (0.8 if reps >= 20 else 0.6),
            "coverage_b_d": summ["b_d"]["coverage_satterthwaite"] >= (0.8 if reps >= 20 else 0.6),
            "tau2_study_recovered": abs(summ["tau2"]["study"]["mean"] - truth["tau2"]["study"]) < 0.5 * truth["tau2"]["study"],
            "tau2_total_recovered": abs(sum(v["mean"] for v in summ["tau2"].values()) - sum(truth["tau2"].values()))
            < 0.35 * sum(truth["tau2"].values()),
        }
        if truth["b_d"] != 0:
            checks["power_d"] = summ["power_d_lr_0_05"] >= 0.7
        summ["checks"] = checks
        summ["all_checks_pass"] = bool(all(checks.values()))
    res["recovery"] = summ
    out.mkdir(parents=True, exist_ok=True)
    rec.to_csv(out / "recovery_replicates.csv", index=False)
    (out / "recovery.json").write_text(json.dumps(_clean(res), indent=2, default=_py))
    if not quiet:
        print(json.dumps(_clean(res.get("recovery")), indent=1))
    return res


# ── command line ─────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["map", "freeze", "analyse", "synthetic"])
    ap.add_argument("--dry-run", action="store_true", help="map: prompts and cost estimate only, no network")
    ap.add_argument("--show", type=int, default=3, help="map --dry-run: user prompts to print")
    ap.add_argument("--save", action="store_true", help="map --dry-run: write prompts and plan to mapping/dry_run/")
    ap.add_argument("--max-usd", type=float, default=None)
    ap.add_argument("--reserve-usd", type=float, default=None)
    ap.add_argument("--only", default="", help="map: comma-separated coder keys")
    ap.add_argument("--key-file", default="", help="env file holding OPENROUTER_API_KEY (read, never printed)")
    ap.add_argument("--adjudications", default=None, help="freeze: adjudication CSV (adj_emotion, adj_comparison, adj_leaves)")
    ap.add_argument("--force", action="store_true", help="freeze: overwrite an existing frozen mapping")
    ap.add_argument("--allow-pending", action="store_true", help="analyse: run although the extraction audit is pending")
    ap.add_argument("--agreed-only", action="store_true",
                    help="analyse: only contrasts the coders agreed on or that were adjudicated (use with --out)")
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--cv", default=None, help="analyse: loso or a number of study folds")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=None)
    a = ap.parse_args()
    if a.part == "map":
        if a.key_file and not a.dry_run:
            eng.load_key_file(a.key_file)
        map_contrasts(a.dry_run, a.max_usd, a.reserve_usd, a.only or None, a.show, a.save)
    elif a.part == "freeze":
        freeze(a.adjudications, a.force)
    elif a.part == "analyse":
        opts = {"allow_pending": a.allow_pending, "agreed_only": a.agreed_only}
        if a.n_perm is not None:
            opts["n_perm"] = a.n_perm
        if a.cv is not None:
            opts["cv"] = a.cv if a.cv == "loso" else int(a.cv)
        analyse(None, opts, Path(a.out) if a.out else None)
    else:
        r = synthetic(a.reps, out=Path(a.out) if a.out else None)
        if not r["recovery"].get("all_checks_pass", True):
            raise SystemExit("synthetic recovery: a check failed (see recovery.json)")


if __name__ == "__main__":
    main()
