"""Offline checks of Stage 23.3, criterion validity at leaf level (11_leaf_criterion_validity.py).

    .venv/bin/python src/reliability/tests/test_criterion_validity_offline.py

No request leaves the machine: every test that touches the mapping step replaces the engine's HTTP
session, the account check and the live price lookup, either with a fake that answers like a coder
or with a function that raises. Every output goes to a temporary directory.

Covered: the dense REML with only a study random effect against the standard random-effects REML of
Stage 18 (src/meta_analysis/_lib.py, used by 08_meta_models.py); the REML and ML deviance and their
analytic gradients against an independent computation with crossed multiple-membership effects; the
blinding of the mapping prompt; answer validation; map --dry-run without any network call; a full
mapping run against a fake OpenRouter with retries, resume, freezing, agreement, adjudication and the
hash check; the corrections file; the analysis on the real benchmark with stand-in Stage 23 inputs;
and parameter recovery on synthetic data, with the figure.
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

import _rescore_engine as eng  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


m11 = _load("leaf_criterion_validity", "src/reliability/11_leaf_criterion_validity.py")
ma = _load("ma_lib", "src/meta_analysis/_lib.py")
TMP = Path(tempfile.mkdtemp(prefix="criterion_offline_"))
BASE_CV = copy.deepcopy(m11.CV)
EFFECTS = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs/07_effects_harmonised.csv"
AGG = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs/07_effects_aggregated.csv"


def reset_engine() -> None:
    eng.STOP.clear()
    eng.STOP_WHY[0] = ""
    eng.SPEND.__init__()
    eng.RETRIES.clear()
    eng.LAST_ERR.clear()


def use_tmp(name: str) -> Path:
    """Point every output path of the stage at a fresh temporary directory."""
    base = TMP / name
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    m11.CV.clear()
    m11.CV.update(copy.deepcopy(BASE_CV))
    for k in ("out_dir", "frozen_mapping", "adjudications_file", "figures_dir"):
        m11.CV["paths"][k] = str(base / Path(BASE_CV["paths"][k]).name)
    m11.CV["paths"]["frozen_mapping"] = str(base / "mapping_frozen.json")
    m11.CV["paths"]["adjudications_file"] = str(base / "adjudications.csv")
    m11.OUT, m11.MAP = base, base / "mapping"
    reset_engine()
    return base


# ── statistics ───────────────────────────────────────────────────────────────

def test_reml_study_only_matches_standard_re() -> None:
    """One random effect with one row per study is the standard random-effects model: tau2, the
    pooled estimate, its SE and the Knapp-Hartung SE must equal Stage 18's REML (fixed-point
    iteration in src/meta_analysis/_lib.py, used by 08_meta_models.py)."""
    agg = pd.read_csv(AGG)
    rng = np.random.default_rng(1)
    sets = [(agg["g"].values, agg["var_g"].values)]
    for _ in range(3):
        k = int(rng.integers(8, 60))
        v = rng.uniform(0.01, 0.2, k)
        sets.append((0.3 + rng.normal(0, math.sqrt(rng.choice([0.0, 0.02, 0.1])), k) + rng.normal(0, np.sqrt(v)), v))
    for y, v in sets:
        ref = ma.random_effects(y, v)
        mm = m11.MetaMM(y, v, np.ones((len(y), 1)), {"study": np.eye(len(y))}, ["intercept"])
        f = mm.fit(reml=True)
        inf = mm.inference(f)["terms"]["intercept"]
        assert abs(f["tau2"]["study"] - ref["tau2"]) <= 1e-5 * max(ref["tau2"], 1e-3), (f["tau2"], ref["tau2"])
        assert abs(inf["estimate"] - ref["estimate"]) < 1e-6 and abs(inf["se"] - ref["se"]) < 1e-6
        s2 = mm.inference(f)["kh_s2"]                   # Stage 18 reports the untruncated Knapp-Hartung SE
        assert abs(inf["se"] * math.sqrt(s2) - ref["se_kh"]) < 1e-6
        assert abs(inf["se_kh"] - inf["se"] * math.sqrt(max(1.0, s2))) < 1e-12
    # a study with two rows: the study effect is shared (three-level model), not a per-row effect
    y, v = agg["g"].values[:40], agg["var_g"].values[:40]
    S = np.eye(20)[np.repeat(np.arange(20), 2)]
    f2 = m11.MetaMM(y, v, np.ones((40, 1)), {"study": S}, ["intercept"]).fit()
    assert f2["converged"] and f2["tau2"]["study"] >= 0


def _dense_dev(y, v, X, Zs, tau, reml):
    """Independent REML and ML deviance (slogdet, explicit solves)."""
    V = np.diag(v) + sum(t * Z @ Z.T for t, Z in zip(tau, Zs))
    Vi = np.linalg.inv(V)
    b = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    r = y - X @ b
    n, p = X.shape
    dev = np.linalg.slogdet(V)[1] + r @ Vi @ r + (n - p if reml else n) * math.log(2 * math.pi)
    return dev + (np.linalg.slogdet(X.T @ Vi @ X)[1] if reml else 0.0)


def test_reml_crossed_multiple_membership() -> None:
    rng = np.random.default_rng(4)
    n = 120
    study = np.eye(100)[np.r_[np.arange(100), rng.integers(0, 100, 20)]]
    leaf = np.zeros((n, 30))
    for i in range(n):
        ls = rng.choice(30, size=int(rng.integers(1, 3)), replace=False)
        leaf[i, ls] = rng.dirichlet(np.ones(len(ls)))
    emo = np.zeros((n, 25))
    for i in range(n):
        emo[i, rng.integers(0, 25)] += 1.0
        if rng.random() < 0.2:
            emo[i, rng.integers(0, 25)] -= 1.0          # emotion against emotion: signed membership
    x = rng.normal(0, 0.3, n)
    v = rng.uniform(0.01, 0.1, n)
    y = 0.1 + 0.5 * x + study @ rng.normal(0, 0.2, 100) + leaf @ rng.normal(0, 0.15, 30) + emo @ rng.normal(0, 0.1, 25) \
        + rng.normal(0, np.sqrt(v))
    X = np.column_stack([np.ones(n), x])
    Z = {"study": study, "leaf": leaf, "emotion": emo}
    mm = m11.MetaMM(y, v, X, Z, ["intercept", "x"])
    tau = {"study": 0.03, "leaf": 0.02, "emotion": 0.01}
    for reml in (True, False):
        e = mm._eval(tau, reml)
        ref = _dense_dev(y, v, X, list(Z.values()), list(tau.values()), reml)
        assert abs(e["dev"] - ref) < 1e-8, (reml, e["dev"], ref)
        g = mm._grad(e, reml, mm.comps)
        for i, k in enumerate(mm.comps):
            h = 1e-6
            t2 = dict(tau)
            t2[k] += h
            fd = (mm._eval(t2, reml)["dev"] - mm._eval({**tau, k: tau[k] - h}, reml)["dev"]) / (2 * h)
            assert abs(g[i] - fd) < 1e-4 * max(1.0, abs(fd)), (reml, k, g[i], fd)
    f = mm.fit(reml=True)
    for k in mm.comps:                                  # a minimum: no perturbation lowers the deviance
        for s in (0.7, 1.4):
            t2 = dict(f["tau2"])
            t2[k] = max(t2[k] * s, 1e-4 if t2[k] == 0 else t2[k] * s)
            assert mm._eval(t2, True)["dev"] >= f["dev"] - 1e-7
    inf = mm.inference(f)["terms"]["x"]
    assert 1 < inf["df_satterthwaite"] <= n - 2 and inf["ci95_satterthwaite"][0] < 0.5 < inf["ci95_satterthwaite"][1] + 0.3
    ci = mm.profile_ci(f, "study")
    assert ci[0] <= f["tau2"]["study"] <= ci[1]


# ── mapping instrument ───────────────────────────────────────────────────────

SENTINELS = {"g": 0.734512, "d": 0.751234, "var_g": 0.0612345, "se_g": 0.2474567, "es_value": 7.654321,
             "es_type": "SENTINEL_ESTYPE", "es_aux": "SENTINEL_ESAUX", "outcome_direction": -1,
             "first_author": "Sentinelauthor", "year": 1987, "doi": "10.9999/sentinel.doi", "record_id": "RSENTINEL01",
             "study_key": "SENTINEL_STUDYKEY", "title": "SENTINEL TITLE OF THE PAPER", "n_total": 4321, "n1": 2161,
             "n2": 2160, "n_analysis": 4321, "sign_note": "SENTINEL_SIGNNOTE p = .0421 t(38) = 2.11",
             "conversion_note": "SENTINEL_CONVERSION", "emotion_block": "SENTINEL_BLOCK",
             "bias_family": "SENTINEL_FAMILY", "canonical_members": "SENTINEL_MEMBERS", "p_value": 0.0421,
             "abstract": "SENTINEL ABSTRACT"}


def test_mapping_prompt_blinded() -> None:
    """The prompt carries only the construct description: never g, a statistic, the sample, the
    title, an author, the year, the DOI or the Stage 18 operationalisation."""
    cb = m11.Codebook()
    row = pd.Series({**SENTINELS, "emotion_construct": "induced sadness", "induction": "film",
                     "comparison": "neutral film", "bias_construct": "optimism about risks",
                     "bias_pole": "greater optimism", "design": "between"})
    user = m11.user_prompt(row)
    full = cb.system + "\n" + user
    for k, val in SENTINELS.items():
        assert str(val) not in full, f"{k} leaked into the prompt"
    for bad in ("SENTINEL", "4321", "1987", "0.73", "p = ", "Hedges", "effect size"):
        assert bad not in user, bad
    assert "induced sadness" in user and "neutral film" in user and "greater optimism" in user
    eff = pd.read_csv(EFFECTS)
    users = [m11.user_prompt(r) for _, r in eff.iterrows()]
    assert len({cb.system}) == 1                        # one system prompt for every contrast: no study information
    for (_, r), u in zip(eff.iterrows(), users):
        for val in (r["doi"], r["record_id"], r["study_key"], f"{r['g']:.2f}", f"{r['g']:.3f}", f"{r['var_g']:.3f}"):
            assert str(val) not in u, (r["record_id"], val)
        assert not re.search(rf"\b{re.escape(str(r['first_author']))}\b", u, re.I), r["record_id"]
        # no number enters the prompt unless the construct description itself contains it
        allowed = set(re.findall(r"\d+", " ".join(m11.blind_view(r).values())))
        assert set(re.findall(r"\d+", u)) <= allowed, (r["record_id"], set(re.findall(r"\d+", u)) - allowed)
    assert set(re.findall(r"^([A-Z][^:\n]+):", users[0], re.M)) == {
        "State manipulated or measured", "How the state was established", "Comparison condition", "Outcome measured",
        "Bias-consistent pole of the outcome", "Design"}
    assert all(lf in cb.system for lf in cb.leaves) and all(t in cb.system for t in cb.terms)
    assert len(cb.leaves) == 241 and len(cb.terms) == 239
    assert "—" not in cb.system and "—" not in m11.USER_TEMPLATE


def test_parse_mapping() -> None:
    cb = m11.Codebook()
    t1, t2, t3 = cb.terms[10], cb.terms[20], cb.terms[30]
    ok = {"emotion": [{"term": t1.upper(), "weight": 3}, {"term": t2, "weight": 1}],
          "comparison": {"kind": "neutral", "terms": []},
          "leaves": [{"leaf_id": "optimism_bias", "weight": 0.6}, {"leaf_id": "salience_bias", "weight": 0.2}],
          "confidence": {"emotion": 4, "bias": 9}, "note": "fine"}
    mp = m11.parse_mapping(ok, cb)
    assert mp["emotion"] == {t1: 0.75, t2: 0.25} and mp["comparison"] == {m11.NEUTRAL: 1.0}
    assert abs(sum(mp["leaves"].values()) - 1) < 1e-12 and mp["confidence_bias"] is None
    lower = {**ok, "comparison": {"kind": "lower level"}}
    assert m11.parse_mapping(lower, cb)["comparison"] == {m11.LOWER: 1.0}
    emo = {**ok, "comparison": {"kind": "emotion", "terms": [{"term": t3, "weight": 1}]}}
    assert m11.parse_mapping(emo, cb)["comparison"] == {t3: 1.0}
    bad = [{**ok, "emotion": [{"term": "not-an-emotion", "weight": 1}]},
           {**ok, "leaves": [{"leaf_id": "family_level_bias", "weight": 1}]},
           {**ok, "leaves": [{"leaf_id": x, "weight": 1} for x in cb.leaves[:4]]},
           {**ok, "comparison": {"kind": "emotion", "terms": []}},
           {**ok, "comparison": {"kind": "other"}},
           {**ok, "emotion": [{"term": t1, "weight": -1}]}]
    for b in bad:
        try:
            m11.parse_mapping(b, cb)
            raise AssertionError(f"accepted {b}")
        except ValueError:
            pass
    assert m11.parse_w(f"{t1}:0.5|{t3}:1.5", set(cb.terms)) == {t1: 0.25, t3: 0.75}


def _no_network(*a, **k):
    raise AssertionError("network call attempted")


def test_map_dry_run_no_network() -> None:
    use_tmp("dry")
    saved = (eng._SESSION.post, eng._SESSION.get, eng._account, eng.live_endpoints, eng.requests.get, eng.requests.post)
    eng._SESSION.post = eng._SESSION.get = _no_network          # type: ignore[method-assign]
    eng._account = eng.live_endpoints = _no_network
    eng.requests.get = eng.requests.post = _no_network
    try:
        plan = m11.map_contrasts(dry_run=True, show=1, save=True)
    finally:
        (eng._SESSION.post, eng._SESSION.get, eng._account, eng.live_endpoints, eng.requests.get, eng.requests.post) = saved
    assert plan["contrasts"] == len(pd.read_csv(EFFECTS)) and plan["usd"] > 0 and plan["within_cap"]
    assert {r["coder"] for r in plan["by_coder"]} == {"v41flash", "haiku"}
    assert all(r["token_calibration"] == "Stage 23 smoke test" for r in plan["by_coder"])
    assert (m11.MAP / "dry_run/system_prompt.txt").exists() and not (m11.MAP / "spend_ledger.jsonl").exists()
    assert not list(m11.MAP.glob("*/cache/*.jsonl")), "the dry run wrote a cache"


# ── a full mapping run against a fake OpenRouter ─────────────────────────────

class FakeCoder:
    """Answers mapping prompts like a coder: deterministic per (model, contrast), the second coder
    disagreeing on about a third of the contrasts; the first attempt of every 7th prompt names an
    unknown leaf (validation fails and the call is retried)."""

    def __init__(self, cb) -> None:
        self.cb, self.lock, self.calls, self.seen = cb, threading.Lock(), 0, {}

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002
        p = json
        user = p["messages"][1]["content"]
        digest = hashlib.sha1((p["model"] + user).encode()).hexdigest()
        with self.lock:
            self.calls += 1
            attempt = self.seen.get(digest, 0)
            self.seen[digest] = attempt + 1
        h = int(hashlib.sha1(user.encode()).hexdigest()[:8], 16)
        second = "haiku" in p["model"]
        shift = 1 if second and h % 3 == 0 else 0
        terms, leaves = self.cb.terms, self.cb.leaves
        ans = {"emotion": [{"term": terms[(h + shift) % len(terms)], "weight": 0.7},
                           {"term": terms[(h + 7) % len(terms)], "weight": 0.3}],
               "comparison": {"kind": ["neutral", "lower_level", "emotion"][h % 3],
                              "terms": [{"term": terms[(h + 11) % len(terms)], "weight": 1}] if h % 3 == 2 else []},
               "leaves": [{"leaf_id": leaves[(h + 5 * shift) % len(leaves)], "weight": 1.0}],
               "confidence": {"emotion": 4, "bias": 3}, "note": "fake"}
        if attempt == 0 and h % 7 == 0:
            ans["leaves"] = [{"leaf_id": "no_such_leaf", "weight": 1}]
        body = {"id": "gen-" + digest[:10], "provider": "Fake", "choices": [{"message": {"content": __import__("json").dumps(ans)}}],
                "usage": {"prompt_tokens": 12000, "completion_tokens": 150, "cost": 1e-5}}

        class R:
            status_code, text = 200, ""

            def json(self_inner):
                return body
        return R()


def _fake_endpoints(model: str) -> list[dict]:
    for m in m11.coder_models():
        if m["model"] == model:
            ep = m["endpoint"]
            return [{"tag": ep["provider"] + "/fp8", "quantization": (ep.get("quantizations") or ["fp8"])[0],
                     "pricing": {"prompt": ep["prompt_usd_m"] / 1e6, "completion": ep["completion_usd_m"] / 1e6},
                     "supported_parameters": []}]
    return []


def test_map_fake_run_freeze_and_adjudication() -> None:
    base = use_tmp("map")
    cb = m11.Codebook()
    fake = FakeCoder(cb)
    saved = (eng._SESSION.post, eng._account, eng.live_endpoints, eng.time.sleep, eng.os.environ.get("OPENROUTER_API_KEY"))
    eng._SESSION.post = fake.post                                   # type: ignore[method-assign]
    eng._account = lambda: {"balance": 100.0, "key_remaining": None, "t": time.time()}
    eng.live_endpoints = _fake_endpoints
    eng.time.sleep = lambda s: None
    eng.os.environ["OPENROUTER_API_KEY"] = "offline-test"
    try:
        m11.map_contrasts(dry_run=False, max_usd=5.0, reserve_usd=2.70)
        n = len(pd.read_csv(EFFECTS))
        first = fake.calls
        assert first >= 2 * n and eng.RETRIES, (first, eng.RETRIES)             # retries happened
        frozen = Path(m11.CV["paths"]["frozen_mapping"])
        df, meta = m11.load_frozen(frozen)
        assert len(df) == n and set(df["source"]) <= {"agreed", "union"} and (df["source"] == "union").any()
        u = df[df["source"] == "union"].iloc[0]
        assert abs(sum(u["emotion"].values()) - 1) < 1e-5 and len(u["emotion"]) == 3        # weighted union
        agr = json.loads((m11.MAP / "agreement.json").read_text())
        assert agr["n_both_coders"] == n and 0 < agr["leaves"]["overlap_kappa"] < 1 and agr["comparison_kind_kappa"] == 1.0
        assert agr["leaves"]["mean_weighted_overlap"] < agr["family"]["mean_weighted_overlap"] + 1e-12
        dis = pd.read_csv(m11.MAP / "adjudication_disagreements.csv")
        assert len(dis) == agr["n_for_adjudication"] > 0 and "g" not in dis.columns and "var_g" not in dis.columns
        led = (m11.MAP / "spend_ledger.jsonl").read_text().splitlines()
        assert len(led) == first
        # resume: everything is cached, nothing is requested again; an existing frozen mapping is kept
        reset_engine()
        try:
            m11.map_contrasts(dry_run=False, max_usd=5.0, reserve_usd=2.70)
            raise AssertionError("an existing frozen mapping was overwritten without --force")
        except SystemExit as exc:
            assert "frozen" in str(exc)
        assert fake.calls == first, "a cached contrast was requested again"
        # adjudication of one listed contrast, refrozen with force
        adj = dis.head(1).copy()
        cid = int(adj["contrast_id"].iat[0])
        adj["adj_leaves"] = "optimism_bias:1"
        adj["adj_comparison"] = m11.NEUTRAL + ":1"
        adj.to_csv(base / "adjudications.csv", index=False)
        res = m11.freeze(force=True)
        df2, _ = m11.load_frozen(frozen)
        row = df2[df2["contrast_id"] == cid].iloc[0]
        assert row["source"] == "adjudicated" and row["leaves"] == {"optimism_bias": 1.0} and row["comparison"] == {m11.NEUTRAL: 1.0}
        assert res["sha256"] != meta["sha256"] and res["n_for_adjudication"] == len(dis) - 1
        # tampering is detected
        doc = json.loads(frozen.read_text())
        doc["contrasts"][0]["leaves"] = {"salience_bias": 1.0}
        frozen.write_text(json.dumps(doc))
        try:
            m11.load_frozen(frozen)
            raise AssertionError("an edited frozen mapping passed the hash check")
        except SystemExit as exc:
            assert "SHA-256" in str(exc)
    finally:
        (eng._SESSION.post, eng._account, eng.live_endpoints, eng.time.sleep, key) = saved
        if key is None:
            eng.os.environ.pop("OPENROUTER_API_KEY", None)
        else:
            eng.os.environ["OPENROUTER_API_KEY"] = key


# ── corrections file and the analysis on the real benchmark ──────────────────

def test_corrections_file() -> None:
    base = use_tmp("corr")
    eff = m11.load_effects(EFFECTS)
    tpl = ROOT / BASE_CV["paths"]["corrections_file"]
    try:
        m11.apply_corrections(eff, tpl)
        raise AssertionError("pending audit rows did not stop the analysis")
    except SystemExit as exc:
        assert "audit" in str(exc) and "Robinson" in str(exc)
    out, log = m11.apply_corrections(eff, tpl, allow_pending=True)
    assert len(out) == len(eff) and [x["action"] for x in log] == ["pending"] * 3
    p = base / "c.csv"
    pd.DataFrame([{"record_id": "RE6EBB6054", "contrast_id": "105", "action": "exclude", "g": "", "var_g": "", "note": "x"},
                  {"record_id": "RBB6327D1F", "contrast_id": "", "action": "correct", "g": "-0.25", "var_g": "0.05",
                   "note": "y"}]).to_csv(p, index=False)
    out, log = m11.apply_corrections(eff, p)
    assert len(out) == len(eff) - 1 and 105 not in set(out["contrast_id"])
    r = out[out["contrast_id"] == 304].iloc[0]
    assert r["g"] == -0.25 and r["var_g"] == 0.05 and abs(r["se_g"] - math.sqrt(0.05)) < 1e-12


def test_analyse_real_benchmark_plumbing() -> None:
    """The analysis on the real benchmark, real Stage 22 matrices and real forecasts, with a stand-in
    mapping and a stand-in Stage 23 matrix (the real ones do not exist yet). Checks the plumbing only:
    alignment, the prediction formulas, the forecast columns, outputs and the figure."""
    base = use_tmp("real")
    cb = m11.Codebook()
    con = m11.load_contrasts()
    rng = np.random.default_rng(8)
    recs = []
    for _, r in con.iterrows():
        ls = list(rng.choice(cb.leaves, size=int(rng.integers(1, 3)), replace=False))
        recs.append({"contrast_id": int(r["contrast_id"]), "record_id": r["record_id"], "study_key": r["study_key"],
                     "desc_sha1": m11.desc_digest(r), "source": "test",
                     "emotion": {cb.terms[int(rng.integers(239))]: 1.0},
                     "comparison": {m11.NEUTRAL: 1.0} if rng.random() < 0.6 else {cb.terms[int(rng.integers(239))]: 1.0},
                     "leaves": dict(zip(ls, rng.dirichlet(np.ones(len(ls)))))})
    m11.write_frozen(recs, {"codebook_hash": "test"}, base / "mapping_frozen.json")
    fam = m11.load_family_matrices(m11.P("stage22_outputs"))
    keys = [m["key"] for m in m11.FULL["models"]]
    assert set(fam) == {m11.MAIN_SET, *keys}, "the real Stage 22 family matrices are expected for this test"
    assert np.allclose(fam[m11.MAIN_SET].values, (sum(fam[k] for k in keys) / len(keys)).values)
    md = base / "s23"
    md.mkdir()
    fam_of = cb.fam_of
    sets = [m11.MAIN_SET, "v41flash"]
    for s in sets:
        F = fam[s]
        M = pd.DataFrame({lf: F[fam_of[lf]] + rng.normal(0, 80, len(F)) for lf in cb.leaves}, index=F.index)
        M.rename_axis("emotion").to_csv(md / f"{s}.csv")
    # the file names of the earlier design are still read when the new ones are absent
    old = base / "s23_old"
    old.mkdir()
    pd.read_csv(md / f"{m11.MAIN_SET}.csv", index_col=0).to_csv(old / "consensus_mean_of_coders.csv")
    assert set(m11.load_leaf_matrices(old, base / "none")) == {m11.MAIN_SET}
    paths = {"frozen_mapping": base / "mapping_frozen.json", "stage23_matrices": md, "figures_dir": base / "figures",
             "corrections_file": ROOT / BASE_CV["paths"]["corrections_file"]}
    opts = {"cv": 5, "n_perm": 49, "profile_models": [], "allow_pending": True, "matrix_sets": sets}
    data = m11.prepare({**m11.default_paths(), **paths}, {**m11.CV["analysis"], **opts})
    assert list(data["sets"]) == sets
    rows, pr = data["rows"], data["sets"][m11.MAIN_SET]
    assert len(rows) == len(con) and {"g_forecast_s18", "g_forecast_panel"} <= set(rows.columns)
    assert rows["g_forecast_s18"].notna().mean() > 0.95
    # prediction formulas, recomputed by hand for a few contrasts
    L = pd.read_csv(md / f"{m11.MAIN_SET}.csv", index_col=0)
    F = fam[m11.MAIN_SET]
    for i in rng.choice(len(rows), 6, replace=False):
        r = rows.iloc[i]
        side = lambda Mx, col: sum(w * Mx.loc[t, col] for t, w in r["map_emotion"].items()) - \
            sum(w * Mx.loc[t, col] for t, w in r["map_comparison"].items() if t not in m11.TOKENS)  # noqa: E731
        xl = sum(w * side(L, lf) for lf, w in r["map_leaves"].items()) / 1000
        xf = sum(w * side(F, fam_of[lf]) for lf, w in r["map_leaves"].items()) / 1000
        fmean = L.T.groupby(pd.Series(fam_of)).mean().T
        fm = sum(w * side(fmean, fam_of[lf]) for lf, w in r["map_leaves"].items()) / 1000
        assert abs(pr["x_leaf"].iat[i] - xl) < 1e-9 and abs(pr["x_family"].iat[i] - xf) < 1e-9
        assert abs(pr["x_fammean"].iat[i] - fm) < 1e-9 and abs(pr["x_dev"].iat[i] - (xl - fm)) < 1e-9
        mem = [m for m in r["canonical_members"].split("|") if m in F.index]
        assert abs(pr["x_forced"].iat[i] - F.loc[mem, r["bias_family"]].mean() / 1000) < 1e-9
    res = m11.analyse(paths, opts, out=base / "analysis", quiet=True)
    for s in sets:
        ms = res["sets"][s]["models"]
        assert set(ms) == set(m11.MODELS) and all(m["converged"] for m in ms.values())
        assert {t["model"] for t in res["sets"][s]["lr_tests"]} >= {"M1", "M2", "M3", "M3b", "F"}
        assert "permutation" in ms["M3"] and ms["M3"]["permutation"]["term"] == "x_dev"
    assert set(res["forecasts"]["models"]) == {"M0", "RP18", "RPpanel"}
    assert res["forecasts"]["models"]["RP18"]["terms"]["g_forecast_s18"]["estimate"] > 0   # the known validity of 18.9
    for f in ("criterion_results.json", "results.md", "tables/fixed_effects.csv", "tables/variance_components.csv",
              "tables/lr_tests.csv", "tables/cross_validation.csv", "tables/contrast_predictions.csv"):
        assert (base / "analysis" / f).exists(), f
    for s in sets:
        for ext in ("png", "pdf"):
            assert (base / "figures" / f"fig_leaf_criterion_{s}.{ext}").stat().st_size > 10_000
    assert "—" not in (base / "analysis/results.md").read_text()


# ── synthetic recovery ───────────────────────────────────────────────────────

def test_synthetic_recovery() -> None:
    base = use_tmp("synthetic")
    res = m11.synthetic(reps=8, out=base, cv=5, n_perm=99, quiet=True)
    fr, rec = res["full_run"], res["recovery"]
    t = res["truth"]
    for k, term in (("b_family", fr["b_family"]), ("b_d", fr["b_d"])):
        assert abs(term["estimate"] - t[k]) < 4 * term["se"], (k, term)
    assert fr["lr_M3_vs_M1"]["p"] < 0.05 and fr["cv_r_M3"] > 0.1 and fr["cv_skill_M3"] > 0
    ci = fr["tau2_profile_ci95"]["study"]
    assert ci[0] < t["tau2"]["study"] * 2.5 and ci[1] > t["tau2"]["study"] / 2.5, ci
    assert rec["all_checks_pass"], rec["checks"]
    for ext in ("png", "pdf"):
        assert (base / "analysis/figures" / f"fig_leaf_criterion_{m11.MAIN_SET}.{ext}").exists()
    assert (base / "recovery.json").exists()


TESTS = [test_reml_study_only_matches_standard_re, test_reml_crossed_multiple_membership, test_mapping_prompt_blinded,
         test_parse_mapping, test_map_dry_run_no_network, test_map_fake_run_freeze_and_adjudication,
         test_corrections_file, test_analyse_real_benchmark_plumbing, test_synthetic_recovery]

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
