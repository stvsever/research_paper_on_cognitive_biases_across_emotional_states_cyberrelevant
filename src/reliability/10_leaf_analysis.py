"""Stage 23.2 - analysis of the leaf-level ECBSS (after 09_leaf_rescore.py run and assemble).

    python3 src/reliability/10_leaf_analysis.py            # full outputs -> src/review_stages/23_leaf_rescore/analysis/
    python3 src/reliability/10_leaf_analysis.py smoke      # what the smoke-test cells allow -> analysis/smoke/
    python3 src/reliability/10_leaf_analysis.py pairs      # rebuild near_duplicate_pairs.csv from leaf_definitions_review.md

No network calls. Reads the assembled Stage 23 outputs (outputs/<model>/a<n>/), the Stage 22 family
matrices and V-A-C-U-S ratings (src/review_stages/22_full_rescore/outputs/), and writes
analysis/leaf_results.json, analysis/tables/*.csv, analysis/matrices/*.csv and analysis/results.md.

Sections
  a  the 239 x 241 matrix per coder, the primary as the mean of its two administrations, and the
     five-coder consensus (mean of the five matrices)
  b  primary test-retest at leaf level: ICC(2,1), ICC(3,1), SEM, SDC, sign flips (Stage 19 definitions)
  c  five-coder agreement: ICC(2,1), ICC(2,5), pairwise r
  d  leaf to family: the mean over a family's leaves against the Stage 22 family score per emotion,
     the share of within-family variance between leaves, and whether leaf deviations exceed
     measurement error (retest of the deviations, error-corrected interaction variance)
  e  components at leaf level: family-specific slopes (never a common slope across families),
     within-family R2, cross-validated R2 with folds over emotions (five components against
     valence only, and leaf-specific slopes), a crossed random-intercepts model (emotion; leaf nested
     in family), an emotion-level permutation test per component (Freedman-Lane), and component
     correlations and VIFs
  f  near-duplicate pairs flagged in leaf_definitions_review.md: within-pair agreement against
     random leaf pairs from the same families
  g  randomisation checks: position in batch and batch size (mixed model with emotion, leaf and call
     random intercepts) and batch-mate context (emotion and leaf random intercepts, cluster-robust
     by emotion), on the score and on the within-cell deviation; and the agreement between samples
     within a cell for the coders

Mixed models are fitted by exact REML for crossed random intercepts (Henderson's mixed-model
equations, variance ratios optimised on the profiled restricted likelihood; checked against
statsmodels in src/reliability/tests/test_rescore_offline.py).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import linalg, optimize, sparse, stats

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config/leaf_rescore.yaml").read_text())
STAGE = ROOT / "src/review_stages/23_leaf_rescore"
S23_OUT = STAGE / "outputs"
S22_OUT = ROOT / "src/review_stages/22_full_rescore/outputs"
AN = STAGE / "analysis"
PAIRS = STAGE / "near_duplicate_pairs.csv"
REVIEW = ROOT / "src/ontologies/taxonomy/leaf_definitions_review.md"
DEFS = ROOT / "src/ontologies/taxonomy/leaf_definitions.json"
DIMS = ["V", "A", "C", "U", "S"]
SEED = 20261213
N_PERM = 2000
N_FOLDS = 10


# ── statistics ───────────────────────────────────────────────────────────────

def icc_2(x: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k) for an n x k matrix without missing values (as Stage 22)."""
    n, k = x.shape
    gm = x.mean()
    ssr = k * ((x.mean(1) - gm) ** 2).sum()
    ssc = n * ((x.mean(0) - gm) ** 2).sum()
    sse = ((x - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)),
            float((msr - mse) / (msr + (msc - mse) / n)))


def icc_1(x: np.ndarray) -> tuple[float, float]:
    """One-way random ICC(1,1) and ICC(1,k): exchangeable samples within a target."""
    n, k = x.shape
    msb = k * ((x.mean(1) - x.mean()) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw)), float((msb - msw) / msb)


def agreement(x: np.ndarray, y: np.ndarray) -> dict:
    """Test-retest agreement with the Stage 19 definitions (03_test_retest_metrics.agreement), plus sign flips."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    icc21, _ = icc_2(np.column_stack([x, y]))
    M = np.column_stack([x, y])
    msr = 2 * ((M.mean(1) - M.mean()) ** 2).sum() / (n - 1)
    mse = (((M - M.mean(1, keepdims=True) - M.mean(0) + M.mean()) ** 2).sum()) / (n - 1)
    icc31 = float((msr - mse) / (msr + mse))
    diff = y - x
    sd_pooled = float(np.std(np.concatenate([x, y]), ddof=1))
    sem = sd_pooled * math.sqrt(max(0.0, 1.0 - icc21))
    nz = (x != 0) | (y != 0)
    flip = x * y < 0
    sq = diff ** 2
    return {"n": int(n), "pearson_r": float(stats.pearsonr(x, y)[0]), "spearman_rho": float(stats.spearmanr(x, y)[0]),
            "icc21": icc21, "icc31": icc31, "mean_abs_diff": float(np.abs(diff).mean()),
            "median_abs_diff": float(np.median(np.abs(diff))), "mean_diff": float(diff.mean()),
            "rmse": float(np.sqrt(sq.mean())), "sd_pooled": sd_pooled, "sem": float(sem),
            "sdc95": float(1.96 * math.sqrt(2) * sem),
            "sign_concordance": float(np.mean(np.sign(x[nz]) == np.sign(y[nz]))) if nz.any() else float("nan"),
            "sign_flip_share": float(flip.mean()),
            "sign_flip_share_of_squared_disagreement": float(sq[flip].sum() / sq.sum()) if sq.sum() > 0 else 0.0,
            "pearson_r_without_sign_flips": float(stats.pearsonr(x[~flip], y[~flip])[0]) if (~flip).sum() > 2 else None,
            **{f"pct_within_{t}": float(np.mean(np.abs(diff) <= t) * 100) for t in (50, 100, 200)}}


def crossed_reml(y: np.ndarray, X: np.ndarray, factors: dict[str, np.ndarray], names: list[str] | None = None,
                 absorb: tuple[str, np.ndarray] | None = None, cluster: np.ndarray | None = None) -> dict:
    """REML fit of y = X b + sum_k Z_k u_k (+ W v) + e with independent random intercepts per factor.

    Henderson's mixed-model equations with C = [[X'X, X'Z], [Z'X, Z'Z + G^-1]] (G in units of the
    residual variance): -2 log L_R = (n - p) log(y'Py / (n - p)) + sum_k q_k log g_k + log|C| + const,
    minimised over log g_k. Exact for crossed and nested designs; only matrices of size p + q are
    factorised. `absorb` adds one more random intercept with many levels (for example the call, so
    that a shift shared by all items of a call is a variance component): its block of C is diagonal
    and is absorbed exactly through the Schur complement, with the levels grouped by their size.
    `cluster` (without `absorb`) adds cluster-robust standard errors: sandwich around the GLS
    estimator with V^-1 e = (y - X b - Z u) / s2, small-sample factor G / (G - 1).
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, p = X.shape
    blocks, qs = [], []
    for codes in factors.values():
        c = pd.factorize(np.asarray(codes))[0]
        q = int(c.max()) + 1
        blocks.append(sparse.csr_matrix((np.ones(n), (np.arange(n), c)), shape=(n, q)))
        qs.append(q)
    Z = sparse.hstack(blocks).tocsr()
    ZtZ = (Z.T @ Z).toarray()
    ZtX = np.asarray(Z.T @ X)
    M0 = np.block([[X.T @ X, ZtX.T], [ZtX, ZtZ]])
    rhs = np.concatenate([X.T @ y, np.asarray(Z.T @ y).ravel()])
    yty = float(y @ y)
    starts = np.cumsum([p] + qs[:-1])
    dg = np.arange(M0.shape[0])
    groups = []                                   # absorbed factor: (level size, count, G'G, G'r, r'r) per size
    if absorb is not None:
        a = pd.factorize(np.asarray(absorb[1]))[0]
        W = sparse.csr_matrix((np.ones(n), (np.arange(n), a)), shape=(n, int(a.max()) + 1))
        G = (W.T @ sparse.hstack([sparse.csr_matrix(X), Z]).tocsr()).toarray()
        r2 = np.asarray(W.T @ y).ravel()
        size = np.asarray(W.sum(0)).ravel()
        for sz in np.unique(size):
            k = size == sz
            groups.append((float(sz), int(k.sum()), G[k].T @ G[k], G[k].T @ r2[k], float(r2[k] @ r2[k])))
    n_theta = len(qs) + (1 if absorb is not None else 0)

    def parts(theta):
        C = M0.copy()
        for s0, q, t in zip(starts, qs, theta):
            C[dg[s0:s0 + q], dg[s0:s0 + q]] += math.exp(-t)
        r1, extra_ld, extra_rr, bdr = rhs, 0.0, 0.0, 0.0
        if groups:
            bdr = np.zeros_like(rhs)
            for sz, cnt, H, h, rr in groups:
                d = sz + math.exp(-theta[-1])
                C -= H / d
                bdr = bdr + h / d
                extra_rr += rr / d
                extra_ld += cnt * math.log(d)
            r1 = rhs - bdr
        cf = linalg.cho_factor(C, check_finite=False)
        sol = linalg.cho_solve(cf, r1, check_finite=False)
        ypy = yty - float(rhs @ sol) - extra_rr + (float(bdr @ sol) if groups else 0.0)
        return cf, sol, ypy, 2.0 * float(np.log(np.diag(cf[0])).sum()) + extra_ld

    q_all = qs + ([sum(g[1] for g in groups)] if groups else [])

    def f(theta):
        try:
            _, _, ypy, ld = parts(theta)
        except (linalg.LinAlgError, ValueError):
            return 1e300
        if not ypy > 0:
            return 1e300
        return (n - p) * math.log(ypy / (n - p)) + sum(q * t for q, t in zip(q_all, theta)) + ld

    # The objective is flat where a variance ratio is negligible, so a gradient method can stop in a
    # corner with every ratio at the bound: several starts, then coordinate-wise grid searches with a
    # bounded one-dimensional refinement, then a final polish.
    bounds = [(-20.0, 12.0)] * n_theta
    best = None
    for x0 in (np.full(n_theta, -1.0), np.full(n_theta, 1.0), np.full(n_theta, -4.0)):
        r = optimize.minimize(f, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    th, fbest = np.array(best.x, float), float(best.fun)
    for _ in range(3):
        moved = False
        for k in range(n_theta):
            def fk(v, k=k):
                t2 = th.copy()
                t2[k] = v
                return f(t2)
            grid = np.arange(-14.0, 9.0, 1.0)
            vals = [fk(g) for g in grid]
            g0 = float(grid[int(np.argmin(vals))])
            r1 = optimize.minimize_scalar(fk, bounds=(max(-20.0, g0 - 1.0), min(12.0, g0 + 1.0)), method="bounded")
            cand, fc = (r1.x, r1.fun) if r1.fun < min(vals) else (g0, min(vals))
            if fc < fbest - 1e-9:
                th[k], fbest, moved = cand, fc, True
        if not moved:
            break
    r = optimize.minimize(f, th, method="L-BFGS-B", bounds=bounds)
    best = r if r.fun <= fbest else optimize.OptimizeResult(x=th, fun=fbest, success=True)
    cf, sol, ypy, _ = parts(best.x)
    s2 = ypy / (n - p)
    cov = s2 * linalg.cho_solve(cf, np.eye(M0.shape[0])[:, :p], check_finite=False)[:p]
    beta, se = sol[:p], np.sqrt(np.clip(np.diag(cov), 0, None))
    names = names or [f"x{i}" for i in range(p)]
    se_rob = None
    if cluster is not None and absorb is None:
        r = (y - X @ beta - Z @ sol[p:]) / s2
        g = pd.factorize(np.asarray(cluster))[0]
        G_ = int(g.max()) + 1
        Sg = np.asarray(sparse.csr_matrix((np.ones(n), (g, np.arange(n))), shape=(G_, n)) @ (X * r[:, None]))
        cov_rob = cov @ (Sg.T @ Sg * G_ / (G_ - 1)) @ cov
        se_rob = dict(zip(names, np.sqrt(np.clip(np.diag(cov_rob), 0, None)).tolist()))
    vnames = list(factors) + ([absorb[0]] if absorb is not None else [])
    var = {"residual": float(s2), **{k: float(math.exp(t) * s2) for k, t in zip(vnames, best.x)}}
    return {"n": int(n), "beta": dict(zip(names, beta.tolist())), "se": dict(zip(names, se.tolist())),
            "variance": var, "converged": bool(best.success), "neg2_reml": float(best.fun), "se_robust": se_rob,
            "_beta": beta, "_se": se, "_cov": cov}


def term(fit: dict, name: str, robust: bool = False) -> dict:
    b = fit["beta"][name]
    s = fit["se_robust"][name] if robust else fit["se"][name]
    out = {"estimate": b, "se": s, "ci95": [b - 1.96 * s, b + 1.96 * s], "z": b / s if s > 0 else float("nan"),
           "p": float(2 * stats.norm.sf(abs(b / s))) if s > 0 else float("nan")}
    if robust:
        out["se_model_based"] = fit["se"][name]
    return out


# ── inputs ───────────────────────────────────────────────────────────────────

def _models() -> list[dict]:
    return CFG["models"]


def _primary() -> str:
    return next(m["key"] for m in _models() if m["scoring"]["readout"] == "logprob")


def load_stage23(s23: Path) -> dict:
    """Per model: the passes (long tables), the matrices and the leaf metadata."""
    out: dict = {}
    for m in _models():
        key, d = m["key"], s23 / m["key"]
        if m["scoring"]["readout"] == "logprob":
            adms = sorted(int(p.name[1:]) for p in d.glob("a*") if p.name[1:].isdigit() and (p / "ecbss_matrix.csv").exists())
            if not adms:
                continue
            mats = {a: pd.read_csv(d / f"a{a}/ecbss_matrix.csv", index_col="emotion") for a in adms}
            longs = []
            for a in adms:
                lg = pd.read_csv(d / f"a{a}/cells_long.csv")
                longs.append(lg.assign(pass_id=f"a{a}"))
            out[key] = {"label": m["label"], "readout": "logprob", "adm_mats": mats,
                        "matrix": sum(mats.values()) / len(mats), "long": pd.concat(longs, ignore_index=True)}
        else:
            if not (d / "a1/ecbss_matrix.csv").exists():
                continue
            lg = pd.read_csv(d / "a1/cells_long.csv")
            lg["pass_id"] = "s" + lg["sample"].astype(str)
            out[key] = {"label": m["label"], "readout": "sample_mean",
                        "matrix": pd.read_csv(d / "a1/ecbss_matrix.csv", index_col="emotion"),
                        "cells": pd.read_csv(d / "a1/cells.csv"), "long": lg}
    return out


def leaf_meta(data: dict) -> pd.DataFrame:
    lg = next(iter(data.values()))["long"]
    return lg.drop_duplicates("leaf_id").set_index("leaf_id")[["family", "cluster"]]


def load_stage22(s22: Path, keys: list[str], emotions: list[str], fams: list[str]) -> dict:
    """Per model: the Stage 22 family matrix and the V-A-C-U-S ratings (mean over its administrations)."""
    out = {}
    for k in keys:
        adms = sorted(p for p in (s22 / k).glob("a*") if (p / "emotion_vacus.csv").exists())
        if not adms:
            continue
        vac = sum(pd.read_csv(p / "emotion_vacus.csv").set_index("emotion")[DIMS].astype(float) for p in adms) / len(adms)
        fm = [pd.read_csv(p / "ecbss_direct.csv", index_col="emotion") for p in adms if (p / "ecbss_direct.csv").exists()]
        out[k] = {"vacus": vac.reindex(emotions), "family": (sum(fm) / len(fm)).reindex(index=emotions, columns=fams)
                  if fm else None, "administrations": [p.name for p in adms]}
    return out


# ── near-duplicate pairs from the definitions review ─────────────────────────

REL_RANK = ["near_duplicate", "nested", "counterpart", "sibling", "distinguished", "related"]
PAIR_EXCLUDE = {("misattribution_of_affect", "misattribution"):
                "the note refers to misattribution of arousal, not to the misattribution leaf"}


def classify_relation(note: str, mention: str) -> str:
    clause = next((c for c in re.split(r"[;.]\s*", note) if mention in c), note)
    if re.search(r"\bnot the\b|\bis the separate\b", clause):
        return "distinguished"
    if "other two types" in clause:
        return "sibling"
    if "counterpart" in note.lower():
        return "counterpart"
    if re.search(r"near-duplicate|near-synonym|overlap|close to|interchangeabl", note, re.I):
        return "near_duplicate"
    if re.search(r"umbrella|sub-form|specific form|specific case|general form|extreme form|contains|combines|"
                 r"mechanism|formal model", note, re.I):
        return "nested"
    return "related"


def build_pairs(review: Path = REVIEW, defs_path: Path = DEFS) -> pd.DataFrame:
    """Every pair of leaves that a note in the review names together, with its relation class.
    Analysed as flagged overlaps: near_duplicate and nested. Counterparts (horn and halo effect),
    siblings and explicitly distinguished pairs are kept as contrasts."""
    defs = json.loads(defs_path.read_text())
    lab2id = {v["label"]: k for k, v in defs.items()}
    rows: dict[tuple[str, str], dict] = {}
    for line in review.read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| Family") or line.startswith("| ---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5 or cells[2] not in lab2id:
            continue
        me, note = lab2id[cells[2]], cells[4]
        for other in dict.fromkeys(t for t in re.findall(r"[a-z][a-z0-9_]+", note) if t in defs and t != me):
            if (me, other) in PAIR_EXCLUDE:
                continue
            rel = classify_relation(note, other)
            a, b = sorted([me, other])
            old = rows.get((a, b))
            if old is None or REL_RANK.index(rel) < REL_RANK.index(old["relation"]):
                rows[(a, b)] = {"leaf_a": a, "leaf_b": b, "family_a": defs[a]["family"], "family_b": defs[b]["family"],
                                "same_family": defs[a]["family"] == defs[b]["family"], "relation": rel,
                                "source_leaf": me, "note": note}
    df = pd.DataFrame(rows.values()).sort_values(["relation", "leaf_a", "leaf_b"],
                                                 key=lambda s: s.map(REL_RANK.index) if s.name == "relation" else s)
    df["flagged_overlap"] = df["relation"].isin(["near_duplicate", "nested"])
    return df.reset_index(drop=True)


def load_pairs() -> pd.DataFrame:
    if not PAIRS.exists():
        build_pairs().to_csv(PAIRS, index=False)
    return pd.read_csv(PAIRS)


# ── analysis sections ────────────────────────────────────────────────────────

def family_index(cols: list[str], meta: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    fams = list(dict.fromkeys(meta.loc[cols, "family"]))
    return fams, np.array([fams.index(f) for f in meta.loc[cols, "family"]])


def section_b(prim: dict) -> dict:
    mats = prim["adm_mats"]
    if len(mats) < 2:
        return {"available": False, "reason": "one administration only"}
    a1, a2 = mats[min(mats)], mats[max(mats)].reindex(index=mats[min(mats)].index, columns=mats[min(mats)].columns)
    res = {"available": True, "readout": agreement(a1.values.ravel(), a2.values.ravel())}
    lg = prim["long"]
    if "ecbss_stated" in lg:
        st = lg.pivot_table(index=["emotion", "leaf_id"], columns="pass_id", values="ecbss_stated")
        if st.shape[1] >= 2:
            res["stated_integers"] = agreement(st.iloc[:, 0].values, st.iloc[:, 1].values)
    return res


def section_b_by_family(prim: dict, meta: pd.DataFrame) -> pd.DataFrame:
    mats = prim["adm_mats"]
    a1, a2 = mats[min(mats)], mats[max(mats)]
    rows = []
    for f, g in meta.loc[a1.columns].groupby("family", sort=False):
        ag = agreement(a1[g.index].values.ravel(), a2[g.index].values.ravel())
        rows.append({"family": f, "n_leaves": len(g), **{k: ag[k] for k in ("icc21", "icc31", "sem", "sdc95",
                                                                             "sign_flip_share", "pearson_r")}})
    return pd.DataFrame(rows)


def section_c(mats: dict[str, pd.DataFrame], meta: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    keys = list(mats)
    X = np.column_stack([mats[k].values.ravel() for k in keys])
    ok = np.isfinite(X).all(1)
    X = X[ok]
    icc21, icc2k = icc_2(X)
    R = np.corrcoef(X.T)
    res = {"coders": keys, "n_cells": int(ok.sum()), "icc21": icc21, f"icc2{len(keys)}": icc2k,
           "pairwise_r": pd.DataFrame(R, index=keys, columns=keys).round(4).to_dict(),
           "pairwise_r_range": [float(R[np.triu_indices(len(keys), 1)].min()), float(R[np.triu_indices(len(keys), 1)].max())],
           "r_with_mean_of_others": {k: float(stats.pearsonr(X[:, j], np.delete(X, j, 1).mean(1))[0])
                                     for j, k in enumerate(keys)}}
    # agreement on the leaf-level information alone: deviations from the family profile per emotion
    dev = np.column_stack([leaf_deviations(mats[k], meta).values.ravel() for k in keys])
    res["icc21_leaf_deviations"], res[f"icc2{len(keys)}_leaf_deviations"] = icc_2(dev)
    return res, pd.DataFrame(R, index=keys, columns=keys)


def leaf_deviations(Y: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Emotion x leaf interaction within family: y - leaf mean - (family profile - family mean)."""
    fams, fi = family_index(list(Y.columns), meta)
    V = Y.values - Y.values.mean(0)
    for j in range(len(fams)):
        V[:, fi == j] -= V[:, fi == j].mean(1, keepdims=True)
    return pd.DataFrame(V, index=Y.index, columns=Y.columns)


def section_d(Y: pd.DataFrame, fam22: pd.DataFrame | None, meta: pd.DataFrame, err_var: float | None) -> tuple[dict, pd.DataFrame]:
    fams, fi = family_index(list(Y.columns), meta)
    E = Y.shape[0]
    rows, res = [], {}
    lbar = pd.DataFrame({f: Y.loc[:, fi == j].mean(axis=1) for j, f in enumerate(fams)})
    tot = {"ss_total": 0.0, "ss_emotion": 0.0, "ss_leaf": 0.0, "ss_interaction": 0.0, "df_interaction": 0}
    for j, f in enumerate(fams):
        B = Y.loc[:, fi == j].values
        nf = B.shape[1]
        gm = B.mean()
        ss_t = ((B - gm) ** 2).sum()
        ss_e = nf * ((B.mean(1) - gm) ** 2).sum()
        ss_l = E * ((B.mean(0) - gm) ** 2).sum()
        ss_i = ss_t - ss_e - ss_l
        df_i = (E - 1) * (nf - 1)
        row = {"family": f, "n_leaves": nf, "share_between_leaves": (ss_l + ss_i) / ss_t if ss_t else float("nan"),
               "share_leaf_main": ss_l / ss_t, "share_leaf_x_emotion": ss_i / ss_t, "share_family_profile": ss_e / ss_t}
        if err_var is not None and df_i > 0:
            ms_i = ss_i / df_i
            row.update({"ms_leaf_x_emotion": ms_i, "error_variance": err_var,
                        "leaf_x_emotion_reliability": max(0.0, (ms_i - err_var) / ms_i)})
        if fam22 is not None and f in fam22:
            x, z = lbar[f].values, fam22[f].values
            ok = np.isfinite(x) & np.isfinite(z)
            row.update({"r_leaf_mean_vs_stage22_family": float(stats.pearsonr(x[ok], z[ok])[0]) if ok.sum() > 2 else None,
                        "mean_leaf_mean_minus_stage22": float((x[ok] - z[ok]).mean())})
        rows.append(row)
        for k2, v in (("ss_total", ss_t), ("ss_emotion", ss_e), ("ss_leaf", ss_l), ("ss_interaction", ss_i),
                      ("df_interaction", df_i)):
            tot[k2] += v
    df = pd.DataFrame(rows)
    res["share_between_leaves_within_family"] = (tot["ss_leaf"] + tot["ss_interaction"]) / tot["ss_total"]
    res["share_leaf_main"] = tot["ss_leaf"] / tot["ss_total"]
    res["share_leaf_x_emotion"] = tot["ss_interaction"] / tot["ss_total"]
    if err_var is not None:
        ms_i = tot["ss_interaction"] / tot["df_interaction"]
        res.update({"error_variance_per_cell": err_var, "ms_leaf_x_emotion": ms_i,
                    "leaf_x_emotion_reliability": max(0.0, (ms_i - err_var) / ms_i)})
    if fam22 is not None:
        a, b = lbar[fams].values.ravel(), fam22.reindex(columns=fams).values.ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        res["r_leaf_mean_vs_stage22_family_all_cells"] = float(stats.pearsonr(a[ok], b[ok])[0])
        res["r_leaf_mean_vs_stage22_family_median_over_families"] = float(df["r_leaf_mean_vs_stage22_family"].median())
    return res, df


def _hat_q(X: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(X)
    return q


def section_e(Y: pd.DataFrame, vac: pd.DataFrame, meta: pd.DataFrame, rng, n_perm: int = N_PERM,
              n_folds: int = N_FOLDS, reml: bool = True) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Component models at leaf level with family-specific slopes (standardised: per SD of the
    component, in SD of the leaf scores)."""
    cols = list(Y.columns)
    fams, fi = family_index(cols, meta)
    Xr = vac.reindex(Y.index)[DIMS].astype(float).values
    ok = np.isfinite(Xr).all(1) & np.isfinite(Y.values).all(1)
    Xr, Yv = Xr[ok], Y.values[ok]
    E, L = Yv.shape
    Xz = (Xr - Xr.mean(0)) / Xr.std(0)
    sy = Yv.std()
    Yz = Yv / sy
    Yc = Yz - Yz.mean(0)
    nf = np.array([(fi == j).sum() for j in range(len(fams))], float)
    M = np.column_stack([Yc[:, fi == j].mean(1) for j in range(len(fams))])
    ssw_f = np.array([(Yc[:, fi == j] ** 2).sum() for j in range(len(fams))])
    ssw = ssw_f.sum()
    res: dict = {"n_emotions": int(E), "n_leaves": int(L), "y_sd": float(sy)}
    cm = pd.DataFrame(Xr, columns=DIMS).corr()
    res["component_correlations"] = cm.round(4).to_dict()
    res["vif"] = dict(zip(DIMS, np.diag(np.linalg.inv(cm.values)).round(3).tolist()))

    def explained(cols_idx):
        q = _hat_q(Xz[:, cols_idx])
        return ((q.T @ M) ** 2).sum(0)                   # per family: SS of the fitted family profile

    specs = {"five_components": list(range(5)), "valence_only": [0]}
    r2_rows = []
    for name, ci in specs.items():
        ex = explained(ci)
        res[f"r2_within_{name}"] = float((nf * ex).sum() / ssw)
        for j, f in enumerate(fams):
            r2_rows.append({"family": f, "spec": name, "n_leaves": int(nf[j]),
                            "r2_within_family": float(nf[j] * ex[j] / ssw_f[j]),
                            "r2_family_profile": float(ex[j] / (M[:, j] ** 2).sum())})
    q5 = _hat_q(Xz)
    res["r2_within_leaf_specific_slopes"] = float(((q5.T @ Yc) ** 2).sum() / ssw)
    B = np.linalg.lstsq(Xz, M, rcond=None)[0]                      # 5 x families
    Bv = np.linalg.lstsq(Xz[:, [0]], M, rcond=None)[0]
    slope_rows = [{"family": f, "component": d, "beta_ols": float(B[i, j])} for j, f in enumerate(fams)
                  for i, d in enumerate(DIMS)]
    res["valence_only_slopes"] = dict(zip(fams, Bv[0].round(4).tolist()))
    res["valence_slope_sign_by_family"] = {f: int(np.sign(B[0, j])) for j, f in enumerate(fams)}

    # cross-validated R2 with folds over emotions (relative to the training leaf means)
    folds = np.array_split(rng.permutation(E), min(n_folds, E))
    sse = {"valence_only": 0.0, "five_components": 0.0, "five_components_leaf_slopes": 0.0}
    ss_base = 0.0
    for te in folds:
        tr = np.setdiff1d(np.arange(E), te)
        mu = Yz[tr].mean(0)
        xm = Xz[tr].mean(0)
        Xtr, Xte = Xz[tr] - xm, Xz[te] - xm
        Ytr = Yz[tr] - mu
        Mtr = np.column_stack([Ytr[:, fi == j].mean(1) for j in range(len(fams))])
        ss_base += ((Yz[te] - mu) ** 2).sum()
        for name, ci in (("valence_only", [0]), ("five_components", list(range(5)))):
            Bf = np.linalg.lstsq(Xtr[:, ci], Mtr, rcond=None)[0]
            sse[name] += ((Yz[te] - mu - Xte[:, ci] @ Bf[:, fi]) ** 2).sum()
        Bl = np.linalg.lstsq(Xtr, Ytr, rcond=None)[0]
        sse["five_components_leaf_slopes"] += ((Yz[te] - mu - Xte @ Bl) ** 2).sum()
    res["cv_r2"] = {k: float(1 - v / ss_base) for k, v in sse.items()}
    res["cv_folds"] = len(folds)

    # emotion-level permutation tests (Freedman-Lane: residuals of the reduced model permuted over emotions)
    def fl_test(drop: list[int]) -> dict:
        keep = [i for i in range(5) if i not in drop]
        qf, qr = q5, _hat_q(Xz[:, keep])
        fitted_r = qr @ (qr.T @ M)
        resid = M - fitted_r

        def stat(Mx):
            return float((nf * (((qf.T @ Mx) ** 2).sum(0) - ((qr.T @ Mx) ** 2).sum(0))).sum())
        obs = stat(M)
        null = np.array([stat(fitted_r + resid[rng.permutation(E)]) for _ in range(n_perm)])
        return {"delta_r2_within": obs / ssw, "p": float((1 + (null >= obs).sum()) / (n_perm + 1)), "n_perm": n_perm}
    res["permutation"] = {d: fl_test([i]) for i, d in enumerate(DIMS)}
    res["permutation"]["A+C+U+S beyond V"] = fl_test([1, 2, 3, 4])

    tables = {"component_r2": pd.DataFrame(r2_rows)}
    if reml:
        fam_codes = fi
        n = E * L
        y = Yz.ravel()
        frow = np.tile(fam_codes, E)
        Xfix = [np.eye(len(fams))[frow]]
        names = [f"intercept|{f}" for f in fams]
        for i, d in enumerate(DIMS):
            xe = np.repeat(Xz[:, i], L)
            Xfix.append(np.eye(len(fams))[frow] * xe[:, None])
            names += [f"{d}|{f}" for f in fams]
        fit = crossed_reml(y, np.column_stack(Xfix), {"emotion": np.repeat(np.arange(E), L),
                                                     "leaf": np.tile(np.arange(L), E)}, names)
        res["crossed_random_intercepts"] = {"n": n, "variance": fit["variance"], "converged": fit["converged"],
                                            "variance_share": {k: v / sum(fit["variance"].values())
                                                               for k, v in fit["variance"].items()}}
        for r in slope_rows:
            nm = f"{r['component']}|{r['family']}"
            r["beta_reml"], r["se_reml"] = fit["beta"][nm], fit["se"][nm]
    tables["component_slopes"] = pd.DataFrame(slope_rows)
    return res, tables


F_STATS = {"r_leaf_deviation": "Pearson r across emotions of the leaf deviations from the family profile",
           "neg_mean_abs_diff": "minus the mean absolute difference across emotions",
           "r_profile": "Pearson r across emotions of the raw scores"}


def section_f(Y: pd.DataFrame, meta: pd.DataFrame, pairs: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Within-pair agreement of flagged leaf pairs against all other pairs drawn from the same two
    families. Headline statistic: the correlation of the leaf deviations from the family profile,
    the leaf-specific information (raw profiles of same-family leaves share the family profile, so
    their correlation is high for any pair). With two emotions only the absolute difference is used."""
    cols = list(Y.columns)
    P = pairs[pairs["leaf_a"].isin(cols) & pairs["leaf_b"].isin(cols)]
    listed = {frozenset((a, b)) for a, b in zip(P["leaf_a"], P["leaf_b"])}
    fam = meta.loc[cols, "family"]
    Yv = Y.values
    S = {"neg_mean_abs_diff": -np.vstack([np.abs(Yv - Yv[:, [i]]).mean(0) for i in range(len(cols))])}
    if Y.shape[0] > 2:
        S["r_leaf_deviation"] = np.corrcoef(leaf_deviations(Y, meta).values.T)
        S["r_profile"] = np.corrcoef(Yv.T)
    pos = {c: i for i, c in enumerate(cols)}
    by_fam = {f: [pos[c] for c in cols if fam[c] == f] for f in dict.fromkeys(fam)}
    rows = []
    for r in P.itertuples():
        ia, ib = pos[r.leaf_a], pos[r.leaf_b]
        base = [(x, z) for x in by_fam[r.family_a] for z in by_fam[r.family_b]
                if x != z and frozenset((cols[x], cols[z])) not in listed and (r.family_a != r.family_b or x < z)]
        bx, bz = np.array([b[0] for b in base]), np.array([b[1] for b in base])
        row = {"leaf_a": r.leaf_a, "leaf_b": r.leaf_b, "relation": r.relation, "same_family": r.same_family,
               "baseline_n": len(base)}
        for k, M in S.items():
            v, bv = float(M[ia, ib]), M[bx, bz]
            row.update({k: v, f"{k}_baseline_mean": float(np.nanmean(bv)), f"{k}_percentile": float(np.mean(bv < v))})
        rows.append(row)
    df = pd.DataFrame(rows)
    res: dict = {"statistics": {k: F_STATS[k] for k in S}, "headline": "r_leaf_deviation" if "r_leaf_deviation" in S
                 else "neg_mean_abs_diff"}
    groups = [("flagged_overlap", df[df["relation"].isin(["near_duplicate", "nested"])])] + list(df.groupby("relation"))
    for k in S:
        res[k] = {}
        for rel, g in groups:
            if len(g):
                res[k][rel] = {"n_pairs": int(len(g)), "mean_value": float(g[k].mean()),
                               "mean_baseline": float(g[f"{k}_baseline_mean"].mean()),
                               "mean_percentile": float(g[f"{k}_percentile"].mean()),
                               "share_above_baseline_median": float((g[f"{k}_percentile"] > 0.5).mean()),
                               "wilcoxon_p_percentile_vs_0_5": _wilcoxon(g[f"{k}_percentile"].values - 0.5)}
    return res, df


def _wilcoxon(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x) & (x != 0)]
    return float(stats.wilcoxon(x).pvalue) if len(x) >= 6 else None


def add_context(long: pd.DataFrame) -> pd.DataFrame:
    """Batch-mate context per scored value, from independent passes only: the mean over the call's
    other items of their cell value in the other passes, minus the mean of the emotion's other
    cells in those passes (zero in expectation under random batching, whatever the cell values)."""
    lg = long.copy()
    g = lg.groupby(["emotion", "leaf_id"])["ecbss"]
    lg["cell_n"] = g.transform("size")
    lg["cell_mean"] = g.transform("mean")
    lg["dev"] = lg["ecbss"] - lg["cell_mean"]
    if lg["cell_n"].min() < 2:
        lg["ctx"] = np.nan
        return lg
    lg["indep"] = (lg["cell_mean"] * lg["cell_n"] - lg["ecbss"]) / (lg["cell_n"] - 1)
    cs, cn = lg.groupby("call_id")["indep"].transform("sum"), lg.groupby("call_id")["indep"].transform("size")
    es, en = (lg.groupby(["pass_id", "emotion"])["indep"].transform(t) for t in ("sum", "size"))
    lg["ctx"] = (cs - lg["indep"]) / (cn - 1) - (es - lg["indep"]) / (en - 1)
    return lg


def section_g(long: pd.DataFrame, max_size: int | None = None) -> tuple[dict, pd.DataFrame]:
    """Position, batch size and batch-mate context, on the score and on the within-cell deviation.

    Position and batch size: emotion, leaf and call random intercepts (a shift shared by the items of
    a call is a variance component). Batch-mate context: emotion and leaf random intercepts without
    the call intercept, cluster-robust standard errors by emotion (calls are nested in emotions). The
    leave-one-out mate mean is unbiased over random batchings but, within one call, lower for the item
    with the higher own value; a model that compares items within calls would turn that into a
    spurious negative effect."""
    lg = add_context(long)
    max_size = max_size or int(lg["batch_size"].max())
    lg["position_c"] = lg["position"] - lg["position"].mean()
    lg["largest_batch"] = (lg["batch_size"] == max_size).astype(float)
    has_ctx = lg["ctx"].notna().all()
    passes = sorted(lg["pass_id"].unique())
    design = ["position_c"] + (["largest_batch"] if lg["largest_batch"].nunique() > 1 else [])
    res: dict = {"n_values": int(len(lg)), "passes": passes, "max_batch_size": max_size,
                 "n_calls": int(lg["call_id"].nunique())}
    pass_cols = [np.ones(len(lg))] + [(lg["pass_id"] == p).astype(float).values for p in passes[1:]]
    pn = ["intercept"] + [f"pass|{p}" for p in passes[1:]]
    fac = {"emotion": lg["emotion"].values, "leaf": lg["leaf_id"].values}
    cell = lg.groupby(["emotion", "leaf_id"])
    for label, yname in (("score", "ecbss"), ("within_cell_deviation", "dev")):
        if label == "within_cell_deviation" and lg["cell_n"].min() < 2:
            continue
        if label == "score":
            base_cols, base_names, pv = pass_cols, pn, {q: lg[q].values for q in design + ["ctx"]}
        else:   # predictors centred within cell as well (cell fixed effects): no attenuation by the cell mean
            base_cols, base_names = [np.ones(len(lg))], ["intercept"]
            pv = {q: (lg[q] - cell[q].transform("mean")).values for q in design + (["ctx"] if has_ctx else [])}
        if label == "score":
            X = np.column_stack(base_cols + [pv[q] for q in design])
            fit = crossed_reml(lg[yname].values, X, fac, base_names + design, absorb=("call", lg["call_id"].values))
            res[label] = {"terms": {q: term(fit, q) for q in design}, "variance": fit["variance"],
                          "converged": fit["converged"], "model": "emotion, leaf and call random intercepts"}
            if has_ctx:
                Xc = np.column_stack(base_cols + [pv[q] for q in design + ["ctx"]])
                fc = crossed_reml(lg[yname].values, Xc, fac, base_names + design + ["ctx"], cluster=lg["emotion"].values)
                res[label]["terms"]["ctx"] = term(fc, "ctx", robust=True)
                res[label]["ctx_model"] = "emotion and leaf random intercepts; cluster-robust SE by emotion"
        else:
            # deviations sum to zero within a cell, so rows of a cell are not independent: every term with
            # cluster-robust SEs by emotion (cells and calls are nested in emotions)
            terms_w = design + (["ctx"] if has_ctx else [])
            X = np.column_stack(base_cols + [pv[q] for q in terms_w])
            fit = crossed_reml(lg[yname].values, X, fac, base_names + terms_w, cluster=lg["emotion"].values)
            res[label] = {"terms": {q: term(fit, q, robust=True) for q in terms_w}, "variance": fit["variance"],
                          "converged": fit["converged"],
                          "model": "within-cell deviation on within-cell centred predictors; emotion and leaf random "
                                   "intercepts; cluster-robust SE by emotion"}
            # batch (call) shift: a shift shared by a call's items enters the deviation scaled by (1 - 1/k)
            fv = crossed_reml(lg[yname].values, X, fac, base_names + terms_w, absorb=("call", lg["call_id"].values))
            k_ = float(lg["cell_n"].median())
            v = fv["variance"]["call"] / (1 - 1 / k_) ** 2
            res["call_shift"] = {"passes_per_cell": k_, "variance_in_deviation_model": fv["variance"]["call"],
                                 "variance": v, "sd": math.sqrt(v),
                                 "share_of_within_cell_variance": fv["variance"]["call"] / sum(fv["variance"].values())}
    res["position_first_to_last_implied"] = res["score"]["terms"]["position_c"]["estimate"] * (max_size - 1)
    by_pos = lg.groupby("position").agg(n=("ecbss", "size"), mean_score=("ecbss", "mean"),
                                        mean_within_cell_deviation=("dev", "mean")).reset_index()
    by_size = lg.groupby("batch_size").agg(n=("ecbss", "size"), mean_within_cell_deviation=("dev", "mean"))
    res["mean_deviation_by_batch_size"] = by_size["mean_within_cell_deviation"].round(3).to_dict()
    return res, by_pos


def within_cell_agreement(cells: pd.DataFrame) -> dict:
    S = np.array([json.loads(s) for s in cells["ecbss_samples"]], float)
    if S.shape[1] < 2:
        return {"k": int(S.shape[1])}
    i11, i1k = icc_1(S)
    nonneg = S >= 0
    iu = np.triu_indices(S.shape[1], 1)
    return {"k": int(S.shape[1]), "n_cells": int(len(S)), "icc11": i11, "icc1k": i1k,
            "mean_within_cell_sd": float(S.std(1, ddof=1).mean()),
            "share_cells_same_sign_all_samples": float((nonneg.all(1) | (~nonneg).all(1)).mean()),
            "mean_abs_pairwise_diff": float(np.abs(S[:, iu[0]] - S[:, iu[1]]).mean())}


def error_variance(d: dict) -> float | None:
    """Measurement-error variance of one cell score as analysed (the mean of the passes)."""
    if d["readout"] == "logprob":
        mats = d["adm_mats"]
        if len(mats) < 2:
            return None
        diff = (mats[min(mats)] - mats[max(mats)]).values
        return float(np.nanmean(diff ** 2) / 4)           # var(a1 - a2) / 4 = per-administration error / 2
    S = np.array([json.loads(s) for s in d["cells"]["ecbss_samples"]], float)
    return float(S.var(1, ddof=1).mean() / S.shape[1]) if S.shape[1] > 1 else None


# ── main ─────────────────────────────────────────────────────────────────────

def _fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def run_analysis(s23: Path = S23_OUT, s22: Path = S22_OUT, out: Path = AN, n_perm: int = N_PERM) -> dict:
    rng = np.random.default_rng(SEED)
    data = load_stage23(s23)
    if not data:
        raise SystemExit(f"no assembled Stage 23 outputs under {s23}")
    prim = _primary()
    keys = list(data)
    meta = leaf_meta(data)
    ref = data[prim]["matrix"] if prim in data else data[keys[0]]["matrix"]
    emotions, leaves = list(ref.index), list(ref.columns)
    fams = list(dict.fromkeys(meta.loc[leaves, "family"]))
    s22d = load_stage22(s22, keys, emotions, fams)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "matrices").mkdir(parents=True, exist_ok=True)
    res: dict = {"stage22_inputs": {k: v["administrations"] for k, v in s22d.items()}, "models": keys,
                 "labels": {k: data[k]["label"] for k in keys}}

    # a: matrices
    mats = {k: data[k]["matrix"].reindex(index=emotions, columns=leaves) for k in keys}
    for k in keys:
        mats[k].round(2).to_csv(out / "matrices" / f"{k}{'_mean_of_administrations' if k == prim else ''}.csv")
    if prim in data:
        for a, mt in data[prim]["adm_mats"].items():
            mt.reindex(index=emotions, columns=leaves).round(2).to_csv(out / "matrices" / f"{prim}_a{a}.csv")
    consensus = sum(mats.values()) / len(mats) if len(mats) > 1 else None
    if consensus is not None:
        consensus.round(2).to_csv(out / "matrices" / "consensus_mean_of_coders.csv")
    res["a_matrices"] = {k: {"shape": list(mats[k].shape), "complete": bool(mats[k].notna().all().all())} for k in keys}

    # b: primary test-retest
    if prim in data:
        res["b_retest"] = section_b(data[prim])
        if res["b_retest"].get("available"):
            section_b_by_family(data[prim], meta).to_csv(out / "tables/retest_by_family.csv", index=False)
            d1 = leaf_deviations(data[prim]["adm_mats"][1].reindex(index=emotions, columns=leaves), meta).values.ravel()
            d2 = leaf_deviations(data[prim]["adm_mats"][max(data[prim]["adm_mats"])].reindex(index=emotions, columns=leaves),
                                 meta).values.ravel()
            res["b_retest"]["leaf_deviations"] = {"pearson_r": float(stats.pearsonr(d1, d2)[0]),
                                                  "icc21": icc_2(np.column_stack([d1, d2]))[0]}

    # c: coder agreement
    if len(mats) > 1:
        res["c_coders"], pr = section_c(mats, meta)
        pr.round(4).to_csv(out / "tables/coder_pairwise_r.csv")

    # d, e, f per model and for the consensus
    pairs = load_pairs()
    targets = dict(mats)
    if consensus is not None:
        targets["consensus"] = consensus
    d_rows, r2_rows, slope_rows, f_rows = [], [], [], []
    res["d_leaf_to_family"], res["e_components"], res["f_near_duplicates"] = {}, {}, {}
    for k, Y in targets.items():
        if k == "consensus":
            fam22 = [s22d[x]["family"] for x in keys if x in s22d and s22d[x]["family"] is not None]
            fam22 = sum(fam22) / len(fam22) if fam22 else None
            vacs = [s22d[x]["vacus"] for x in keys if x in s22d]
            vac = sum(vacs) / len(vacs) if vacs else None
            ev = [error_variance(data[x]) for x in keys]
            err = float(sum(ev) / len(ev) ** 2) if all(e is not None for e in ev) else None
        else:
            fam22 = s22d.get(k, {}).get("family")
            vac = s22d.get(k, {}).get("vacus")
            err = error_variance(data[k])
        dres, dtab = section_d(Y, fam22, meta, err)
        res["d_leaf_to_family"][k] = dres
        d_rows.append(dtab.assign(model=k))
        if vac is not None:
            eres, etabs = section_e(Y, vac, meta, rng, n_perm=n_perm)
            res["e_components"][k] = eres
            r2_rows.append(etabs["component_r2"].assign(model=k))
            slope_rows.append(etabs["component_slopes"].assign(model=k))
        fres, ftab = section_f(Y, meta, pairs)
        res["f_near_duplicates"][k] = fres
        f_rows.append(ftab.assign(model=k))
    pd.concat(d_rows).to_csv(out / "tables/leaf_to_family_by_family.csv", index=False)
    if r2_rows:
        pd.concat(r2_rows).to_csv(out / "tables/component_r2_by_family.csv", index=False)
        pd.concat(slope_rows).to_csv(out / "tables/component_slopes_by_family.csv", index=False)
        pd.DataFrame([{"model": k, **{f"cv_r2_{s}": v for s, v in e["cv_r2"].items()},
                       "r2_within_five_components": e["r2_within_five_components"],
                       "r2_within_valence_only": e["r2_within_valence_only"],
                       "r2_within_leaf_specific_slopes": e["r2_within_leaf_specific_slopes"],
                       **{f"perm_p_{d}": e["permutation"][d]["p"] for d in e["permutation"]},
                       **{f"perm_delta_r2_{d}": e["permutation"][d]["delta_r2_within"] for d in e["permutation"]}}
                      for k, e in res["e_components"].items()]).to_csv(out / "tables/component_summary.csv", index=False)
        e0 = res["e_components"].get(prim) or next(iter(res["e_components"].values()))
        pd.DataFrame(e0["component_correlations"]).assign(VIF=pd.Series(e0["vif"])).to_csv(
            out / "tables/component_correlations_vif.csv")
    pd.concat(f_rows).to_csv(out / "tables/near_duplicate_pairs_agreement.csv", index=False)

    # g: randomisation checks and within-cell agreement
    res["g_randomisation"], g_rows, wc = {}, [], {}
    for k in keys:
        gres, gtab = section_g(data[k]["long"])
        res["g_randomisation"][k] = gres
        g_rows.append(gtab.assign(model=k))
        if data[k]["readout"] == "sample_mean":
            wc[k] = within_cell_agreement(data[k]["cells"])
    res["g_within_cell_agreement"] = wc
    pd.concat(g_rows).to_csv(out / "tables/randomisation_by_position.csv", index=False)
    pd.DataFrame([{"model": k, "outcome": o, "term": t, **{kk: (v if not isinstance(v, list) else None)
                                                          for kk, v in tv.items()},
                   "ci_low": tv["ci95"][0], "ci_high": tv["ci95"][1]}
                  for k, g in res["g_randomisation"].items() for o in ("score", "within_cell_deviation") if o in g
                  for t, tv in g[o]["terms"].items()]).drop(columns=["ci95"], errors="ignore").to_csv(
        out / "tables/randomisation_effects.csv", index=False)
    if wc:
        pd.DataFrame(wc).T.to_csv(out / "tables/within_cell_agreement.csv")
    (out / "leaf_results.json").write_text(json.dumps(res, indent=2, default=_json))
    (out / "results.md").write_text(results_md(res, prim))
    return res


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def results_md(res: dict, prim: str) -> str:
    L = ["# Stage 23: leaf-level ECBSS, results", "",
         "Generated by `src/reliability/10_leaf_analysis.py` from the assembled outputs; details in `leaf_results.json` "
         "and `tables/`.", ""]
    lab = res["labels"]
    L += ["## a. Matrices", ""]
    for k, v in res["a_matrices"].items():
        L.append(f"- {lab[k]}: {v['shape'][0]} x {v['shape'][1]}, {'complete' if v['complete'] else 'incomplete'}"
                 + (" (mean of the administrations)" if k == prim else ""))
    b = res.get("b_retest") or {}
    L += ["", "## b. Primary test-retest at leaf level", ""]
    if b.get("available"):
        r = b["readout"]
        L += [f"ICC(2,1) {_fmt(r['icc21'])}, ICC(3,1) {_fmt(r['icc31'])}, r {_fmt(r['pearson_r'])}; SEM {_fmt(r['sem'], 1)}, "
              f"SDC {_fmt(r['sdc95'], 1)} points; {100 * r['sign_flip_share']:.1f}% of cells change sign, carrying "
              f"{100 * r['sign_flip_share_of_squared_disagreement']:.0f}% of the squared disagreement (r = "
              f"{_fmt(r['pearson_r_without_sign_flips'])} in the others). Leaf deviations from the family profile: retest r "
              f"{_fmt(b['leaf_deviations']['pearson_r'])}."]
        if "stated_integers" in b:
            L.append(f"Stated integers: ICC(2,1) {_fmt(b['stated_integers']['icc21'])}.")
    else:
        L.append("Not available: " + b.get("reason", "no primary outputs") + ".")
    c = res.get("c_coders")
    L += ["", "## c. Five-coder agreement", ""]
    if c:
        nk = len(c["coders"])
        L.append(f"{nk} coders, {c['n_cells']:,} cells: ICC(2,1) {_fmt(c['icc21'])}, ICC(2,{nk}) "
                 f"{_fmt(c.get(f'icc2{nk}'))}; pairwise r {_fmt(c['pairwise_r_range'][0])} to {_fmt(c['pairwise_r_range'][1])}; "
                 f"on the leaf deviations alone ICC(2,1) {_fmt(c['icc21_leaf_deviations'])}.")
    else:
        L.append("Not available.")
    L += ["", "## d. Leaf to family", "", "| Model | r with Stage 22 family score (all cells) | median r per family | "
          "share of within-family variance between leaves | leaf x emotion share | its reliability |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for k, d in res["d_leaf_to_family"].items():
        L.append(f"| {lab.get(k, k)} | {_fmt(d.get('r_leaf_mean_vs_stage22_family_all_cells'))} | "
                 f"{_fmt(d.get('r_leaf_mean_vs_stage22_family_median_over_families'))} | {_fmt(d['share_between_leaves_within_family'])} | "
                 f"{_fmt(d['share_leaf_x_emotion'])} | {_fmt(d.get('leaf_x_emotion_reliability'))} |")
    L += ["", "The reliability is the share of the leaf x emotion mean square that exceeds the measurement-error variance "
          "(retest for the primary, sample dispersion for the coders): leaf resolution adds information to the extent "
          "that it is high.", "", "## e. Components at leaf level (family-specific slopes)", "",
          "| Model | R2 within, five | R2 within, valence | CV R2, five | CV R2, valence | CV R2, leaf slopes | "
          "permutation p: V, A, C, U, S | A+C+U+S beyond V |", "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for k, e in res["e_components"].items():
        pp = ", ".join(_fmt(e["permutation"][d]["p"]) for d in DIMS)
        L.append(f"| {lab.get(k, k)} | {_fmt(e['r2_within_five_components'])} | {_fmt(e['r2_within_valence_only'])} | "
                 f"{_fmt(e['cv_r2']['five_components'])} | {_fmt(e['cv_r2']['valence_only'])} | "
                 f"{_fmt(e['cv_r2']['five_components_leaf_slopes'])} | {pp} | {_fmt(e['permutation']['A+C+U+S beyond V']['p'])} |")
    e0 = res["e_components"].get(prim)
    if e0:
        signs = list(e0["valence_slope_sign_by_family"].values())
        L += ["", f"Valence slopes ({lab.get(prim, prim)}): positive in {signs.count(1)} families, negative in {signs.count(-1)}; "
              f"VIF {', '.join(f'{d} {v:.2f}' for d, v in e0['vif'].items())}; V-C correlation "
              f"{_fmt(e0['component_correlations']['V']['C'], 2)}."]
        cr = e0.get("crossed_random_intercepts")
        if cr:
            L.append("Crossed random intercepts (emotion; leaf nested in family): variance shares "
                     + ", ".join(f"{k} {v:.3f}" for k, v in cr["variance_share"].items()) + "; slopes per family in "
                     "`tables/component_slopes_by_family.csv`.")
    L += ["", "## f. Near-duplicate pairs", ""]
    L += ["Flagged pairs (near-duplicate or nested in the review notes) against all other pairs from the same two families. "
          "Leaf-deviation r is the headline: raw profiles of same-family leaves share the family profile.", "",
          "| Model | pairs | leaf-deviation r (baseline) | percentile | mean abs. difference (baseline) | percentile | raw r percentile |",
          "| --- | ---: | --- | ---: | --- | ---: | ---: |"]
    for k, f in res["f_near_duplicates"].items():
        dv, ma, rp = (f.get(s_, {}).get("flagged_overlap") for s_ in ("r_leaf_deviation", "neg_mean_abs_diff", "r_profile"))
        if dv and ma:
            L.append(f"| {lab.get(k, k)} | {dv['n_pairs']} | {_fmt(dv['mean_value'])} ({_fmt(dv['mean_baseline'])}) | "
                     f"{_fmt(dv['mean_percentile'], 2)} | {_fmt(-ma['mean_value'], 1)} ({_fmt(-ma['mean_baseline'], 1)}) | "
                     f"{_fmt(ma['mean_percentile'], 2)} | {_fmt(rp['mean_percentile'] if rp else None, 2)} |")
    L += ["", "## g. Randomisation checks", "", "Estimates with 95% intervals, in ECBSS points. Position and batch size: emotion, "
          "leaf and call random intercepts on the score. Batch-mate context (leave-one-out mean of the batch-mates' scores from "
          "the independent passes, relative to the emotion): emotion and leaf random intercepts, cluster-robust by emotion. "
          "Within-cell deviation: deviation from the cell mean over passes on within-cell centred predictors, cluster-robust "
          "by emotion. Call variance: the variance of a shift shared by all items of a call, from the score model and, better "
          "identified, from the within-cell deviations (scaled back by (1 - 1/k)^2).", "",
          "| Model | outcome | position (per step) | largest batch | batch-mate context | call variance |",
          "| --- | --- | --- | --- | --- | ---: |"]
    for k, g in res["g_randomisation"].items():
        for o in ("score", "within_cell_deviation"):
            if o not in g:
                continue
            t = g[o]["terms"]
            cell = lambda n: (f"{t[n]['estimate']:.3f} [{t[n]['ci95'][0]:.3f}, {t[n]['ci95'][1]:.3f}]" if n in t else "-")  # noqa: E731
            cv = g[o]["variance"].get("call") if o == "score" else (g.get("call_shift") or {}).get("variance")
            L.append(f"| {lab.get(k, k)} | {o.replace('_', ' ')} | {cell('position_c')} | {cell('largest_batch')} | {cell('ctx')} | "
                     f"{_fmt(cv, 1)} |")
    wc = res.get("g_within_cell_agreement") or {}
    if wc:
        L += ["", "Agreement between samples within a cell: " + "; ".join(
            f"{lab.get(k, k)} ICC(1,1) {_fmt(v.get('icc11'))}, ICC(1,{v.get('k')}) {_fmt(v.get('icc1k'))}" for k, v in wc.items()) + "."]
    return "\n".join(L) + "\n"


def smoke_analysis(smoke_dir: Path = STAGE / "smoke", s22: Path = S22_OUT, out: Path = AN / "smoke") -> dict:
    """What the smoke-test cells allow: two primary emotions in one administration; coders one emotion, one sample."""
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    res: dict = {"source": str(smoke_dir), "not_possible": {
        "b_retest": "one administration in the smoke test", "c_coders": "the coders scored another emotion than the primary",
        "e_components": "needs many emotions", "g_context": "needs an independent pass",
        "g_within_cell_agreement": "one sample per coder"}}
    prim = _primary()
    p = smoke_dir / f"cells_{prim}.csv"
    if not p.exists():
        raise SystemExit(f"{p} not found")
    lg = pd.read_csv(p).assign(pass_id="a1")
    meta = lg.drop_duplicates("leaf_id").set_index("leaf_id")[["family", "cluster"]]
    Y = lg.pivot_table(index="emotion", columns="leaf_id", values="ecbss")
    leaves = [x for x in meta.index if x in Y.columns]
    Y = Y[leaves]
    fams = list(dict.fromkeys(meta.loc[leaves, "family"]))
    s22d = load_stage22(s22, [prim], list(Y.index), fams)
    res["a_matrix_primary"] = list(Y.shape)
    Y.round(2).to_csv(out / f"matrix_{prim}_smoke.csv")
    dres, dtab = section_d(Y, s22d.get(prim, {}).get("family"), meta, None)
    res["d_leaf_to_family_primary"] = dres
    dtab.to_csv(out / "leaf_to_family_by_family_smoke.csv", index=False)
    fres, ftab = section_f(Y, meta, pairs)
    res["f_near_duplicates_primary"] = fres
    ftab.to_csv(out / "near_duplicate_pairs_smoke.csv", index=False)
    gres, gtab = section_g(lg)
    res["g_randomisation_primary"] = gres
    gtab.to_csv(out / "randomisation_by_position_smoke.csv", index=False)
    res["readout"] = {"cells": int(len(lg)), "distinct_readout": int(lg["ecbss"].round(1).nunique()),
                      "distinct_stated": int(lg["ecbss_stated"].nunique()),
                      "r_readout_stated": float(stats.pearsonr(lg["ecbss"], lg["ecbss_stated"])[0])}
    coders = {}
    for m in _models():
        q = smoke_dir / f"cells_{m['key']}.csv"
        if m["key"] == prim or not q.exists():
            continue
        c = pd.read_csv(q)
        coders[m["key"]] = {"cells": int(len(c)), "calls": int(c["call_id"].nunique()),
                            "batch_sizes": sorted(int(x) for x in c["batch_size"].unique()),
                            "distinct_values": int(c["ecbss"].nunique()),
                            "share_multiple_of_50": float((c["ecbss"] % 50 == 0).mean()),
                            "mean_score_by_position_first_half_minus_second": float(
                                c[c["position"] <= 9]["ecbss"].mean() - c[c["position"] > 9]["ecbss"].mean())}
    res["coders"] = coders
    (out / "leaf_results_smoke.json").write_text(json.dumps(res, indent=2, default=_json))
    t = gres["score"]["terms"]
    md = ["# Stage 23 smoke-test analysis", "",
          f"Primary: {Y.shape[0]} emotions x {Y.shape[1]} leaves, one administration. Not possible on the smoke cells: "
          + "; ".join(f"{k} ({v})" for k, v in res["not_possible"].items()) + ".", "",
          f"- d: leaf mean per family against the Stage 22 family score (22 cells): r "
          f"{_fmt(dres.get('r_leaf_mean_vs_stage22_family_all_cells'))}; share of within-family variance between leaves "
          f"{_fmt(dres['share_between_leaves_within_family'])}.",
          f"- f: {fres['neg_mean_abs_diff'].get('flagged_overlap', {}).get('n_pairs', 0)} flagged pairs; mean absolute "
          f"difference over the two emotions {_fmt(-fres['neg_mean_abs_diff']['flagged_overlap']['mean_value'], 1)} against "
          f"{_fmt(-fres['neg_mean_abs_diff']['flagged_overlap']['mean_baseline'], 1)} for other pairs from the same families "
          f"(mean percentile of similarity {_fmt(fres['neg_mean_abs_diff']['flagged_overlap']['mean_percentile'], 2)}).",
          f"- g: position {t['position_c']['estimate']:.2f} points per step [{t['position_c']['ci95'][0]:.2f}, "
          f"{t['position_c']['ci95'][1]:.2f}]"
          + (f"; largest batch {t['largest_batch']['estimate']:.1f} [{t['largest_batch']['ci95'][0]:.1f}, "
             f"{t['largest_batch']['ci95'][1]:.1f}]" if "largest_batch" in t else "") + " (emotion, leaf and call random intercepts).",
          f"- Readout: {res['readout']['distinct_readout']} distinct values against {res['readout']['distinct_stated']} stated; "
          f"r {_fmt(res['readout']['r_readout_stated'])}.",
          "- Coders (one emotion, four calls each): " + "; ".join(
              f"{k} {v['cells']} cells, {v['distinct_values']} distinct values" for k, v in coders.items()) + "."]
    (out / "results_smoke.md").write_text("\n".join(md) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", nargs="?", default="run", choices=["run", "smoke", "pairs"])
    ap.add_argument("--stage23", default=str(S23_OUT))
    ap.add_argument("--stage22", default=str(S22_OUT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args()
    if a.part == "pairs":
        df = build_pairs()
        df.to_csv(PAIRS, index=False)
        print(df["relation"].value_counts().to_string())
        return
    if a.part == "smoke":
        r = smoke_analysis(s22=Path(a.stage22), out=Path(a.out) if a.out else AN / "smoke")
        print(json.dumps({k: r[k] for k in ("a_matrix_primary", "readout")}, indent=1))
        return
    r = run_analysis(Path(a.stage23), Path(a.stage22), Path(a.out) if a.out else AN, a.n_perm)
    print((Path(a.out) if a.out else AN) / "results.md")
    print(results_md(r, _primary()))


if __name__ == "__main__":
    main()
