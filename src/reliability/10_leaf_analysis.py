"""Stage 23.2 - analysis of the leaf-level ECBSS (after 09_leaf_rescore.py run and assemble).

    python3 src/reliability/10_leaf_analysis.py            # full outputs -> src/review_stages/23_leaf_rescore/analysis/
    python3 src/reliability/10_leaf_analysis.py smoke      # what the smoke-test cells allow -> analysis/smoke/
    python3 src/reliability/10_leaf_analysis.py pairs      # rebuild near_duplicate_pairs.csv from leaf_definitions_review.md

No network calls. Reads the assembled Stage 23 outputs (outputs/<model>/a1 the matrix, a2 the retest
subsample, sensitivity the leaf weights, components_a<n> further V-A-C-U-S administrations), the Stage 22
family matrices and V-A-C-U-S ratings (src/review_stages/22_full_rescore/outputs/), and writes
analysis/leaf_results.json, analysis/tables/*.csv, analysis/matrices/*.csv and analysis/results.md.

No model has a special role. Every main analysis uses the five-model mean (the mean of the five models'
matrices; the components and the analytical prediction likewise); every model is also reported alone.

Sections
  a  the emotion x leaf matrix per model and the five-model mean
  b  test-retest on the retest subsample (the same emotion x 19-leaf cells for every model), per model
     and for the five-model mean, with the Stage 19 definitions:
       instrument level: ICC(2,1), ICC(3,1), SEM, SDC, sign flips (and the stated integers of the readout);
       sub-domain level: by bias family, bias cluster and emotion cluster;
       leaf deviations: retest of the within-family emotion x leaf deviations;
       conclusion level: the main mixed model refitted on the subsample in each administration (each
       with its own V-A-C-U-S administration), coefficient stability, and a difference model;
     and the retest of the V-A-C-U-S ratings (overall and per component)
  c  agreement of the five models: ICC(2,1), ICC(2,5), pairwise r, and on the leaf deviations alone
  d  leaf to family: the mean over a family's leaves against the Stage 22 family score, the share of
     within-family variance between leaves, and its reliability against the retest error variance
  e  components at leaf level
       main mixed model (manuscript): ECBSS(e,l) on the five standardised components, with a random
       intercept for emotion crossed with nested random intercepts for family, cluster within family and
       leaf within cluster; variance components per level; non-parametric checks per coefficient (the
       same model on normal scores of the ranks, the partial Spearman correlation at emotion level, and
       an emotion-level Freedman-Lane permutation test);
       family-specific slopes (RQ4; never a common slope across families): within-family R2,
       cross-validated R2 with folds over emotions, a crossed random-intercepts model (emotion; cluster
       within family; leaf within cluster) with family-specific slopes, an emotion-level Freedman-Lane
       test per component, component correlations and VIFs
  f  near-duplicate pairs flagged in leaf_definitions_review.md: within-pair agreement against random
     leaf pairs from the same families
  g  randomisation checks per model: position in batch and batch size (emotion, leaf and call random
     intercepts) and batch-mate context (emotion and leaf random intercepts, cluster-robust by emotion), on
     the score and on the within-cell deviation (the context needs k passes: estimable for the sampled
     coders, not for the readout model with one full pass); agreement between samples within a cell for the coders
  h  analytical benchmark: E(e,l) = sum_d component(e,d) w~(l,d), the L1-normalised leaf sensitivity
     weights w~, against the direct scores, decomposed by taxonomy level (emotion; family, cluster and
     leaf, each split into its main effect and its interaction with the emotion); agreement of the weights

Mixed models are fitted by exact REML for crossed random intercepts (Henderson's mixed-model
equations, variance ratios optimised on the profiled restricted likelihood; checked against
statsmodels in src/reliability/tests/test_rescore_offline.py).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import linalg, optimize, sparse, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
CFG = yaml.safe_load((ROOT / "src/reliability/settings/leaf_rescore.yaml").read_text())
STAGE = ROOT / "src/review_stages/23_leaf_rescore"
S23_OUT = STAGE / "outputs"
S22_OUT = ROOT / "src/review_stages/22_full_rescore/outputs"
AN = STAGE / "analysis"
PAIRS = STAGE / "near_duplicate_pairs.csv"
REVIEW = ROOT / "src/ontologies/taxonomy/leaf_definitions_review.md"
DEFS = ROOT / (CFG.get("definitions_file") or "src/ontologies/taxonomy/leaf_definitions.json")
EMOTION_CLUSTERS = ROOT / "src/review_stages/analysis_outputs/emotion_cluster_labels.csv"
DIMS = ["V", "A", "C", "U", "S"]
MEAN = "five_model_mean"
SEED = 20261213
N_PERM = 2000
N_FOLDS = 10
RETEST_TAG = str((CFG.get("retest") or {}).get("tag", "a2"))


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
    if n < 3 or np.std(np.concatenate([x, y])) == 0:
        return {"n": int(n)}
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
    minimised over log g_k. Exact for crossed and nested designs (a nested factor is coded by its full
    path, for example family/cluster); only matrices of size p + q are factorised. `absorb` adds one
    more random intercept with many levels (for example the call, so that a shift shared by all items of
    a call is a variance component): its block of C is diagonal and is absorbed exactly through the
    Schur complement, with the levels grouped by their size. `cluster` (without `absorb`) adds
    cluster-robust standard errors: sandwich around the GLS estimator with V^-1 e = (y - X b - Z u) / s2,
    small-sample factor G / (G - 1).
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


def normal_scores(x: np.ndarray) -> np.ndarray:
    """Van der Waerden normal scores of the ranks (average ranks for ties)."""
    x = np.asarray(x, float)
    return stats.norm.ppf(stats.rankdata(x) / (len(x) + 1))


def shares(var: dict) -> dict:
    tot = sum(var.values())
    return {k: v / tot for k, v in var.items()} if tot > 0 else {k: float("nan") for k in var}


# ── inputs ───────────────────────────────────────────────────────────────────

def _models() -> list[dict]:
    return CFG["models"]


def _pass_ids(lg: pd.DataFrame, adm: str) -> pd.Series:
    if "sample" in lg and lg["sample"].notna().all():
        return adm + "s" + lg["sample"].astype(int).astype(str)
    return pd.Series(adm, index=lg.index)


def load_stage23(s23: Path) -> dict:
    """Per model: the matrix (administration 1), the long table of every pass (a1 and the retest),
    the retest cells (the subsample of this design, or every cell of a complete second matrix of the
    earlier design), the coders' cells, and the leaf weights."""
    out: dict = {}
    for m in _models():
        key, d = m["key"], s23 / m["key"]
        if not (d / "a1/ecbss_matrix.csv").exists():
            continue
        readout = m["scoring"]["readout"] == "logprob"
        rec: dict = {"label": m["label"], "readout": "logprob" if readout else "sample_mean",
                     "matrix": pd.read_csv(d / "a1/ecbss_matrix.csv", index_col="emotion")}
        lg1 = pd.read_csv(d / "a1/cells_long.csv")
        lg1["pass_id"] = _pass_ids(lg1, "a1")
        longs = [lg1]
        if (d / "a1/cells.csv").exists():
            rec["cells"] = pd.read_csv(d / "a1/cells.csv")
        d2 = d / RETEST_TAG
        if (d2 / "ecbss_retest.csv").exists() or (d2 / "ecbss_matrix.csv").exists():
            lg2 = pd.read_csv(d2 / "cells_long.csv")
            lg2["pass_id"] = _pass_ids(lg2, RETEST_TAG)
            longs.append(lg2)
            if (d2 / "ecbss_retest.csv").exists():
                r2 = pd.read_csv(d2 / "ecbss_retest.csv")
            else:
                M2 = pd.read_csv(d2 / "ecbss_matrix.csv", index_col="emotion")
                r2 = M2.rename_axis(columns="leaf_id").stack().rename("ecbss").reset_index()
                if "ecbss_stated" in lg2:
                    r2 = r2.merge(lg2[["emotion", "leaf_id", "ecbss_stated"]], on=["emotion", "leaf_id"], how="left")
            rec["retest"] = r2
            if (d2 / "cells.csv").exists():
                rec["retest_cells"] = pd.read_csv(d2 / "cells.csv")
        rec["long"] = pd.concat(longs, ignore_index=True)
        if (d / "sensitivity/weights.csv").exists():
            rec["weights"] = pd.read_csv(d / "sensitivity/weights.csv").set_index("leaf_id")[DIMS].astype(float)
        out[key] = rec
    return out


def leaf_meta(data: dict) -> pd.DataFrame:
    lg = next(iter(data.values()))["long"]
    return lg.drop_duplicates("leaf_id").set_index("leaf_id")[["family", "cluster"]]


def load_stage22(s22: Path, keys: list[str], emotions: list[str], fams: list[str]) -> dict:
    """Per model: the Stage 22 family matrix (mean over its administrations)."""
    out = {}
    for k in keys:
        fm = [pd.read_csv(p / "ecbss_direct.csv", index_col="emotion") for p in sorted((s22 / k).glob("a*"))
              if (p / "ecbss_direct.csv").exists()]
        if fm:
            out[k] = {"family": (sum(fm) / len(fm)).reindex(index=emotions, columns=fams),
                      "administrations": len(fm)}
    return out


def load_components(s22: Path, s23: Path, keys: list[str], emotions: list[str]) -> dict:
    """Per model: every V-A-C-U-S administration (Stage 22 a<n>, then Stage 23 components_a<n>), keyed by
    its number, and their mean (the component scores of the main analyses)."""
    out = {}
    for k in keys:
        files = {}
        for p in sorted((s22 / k).glob("a*")):
            if p.name[1:].isdigit() and (p / "emotion_vacus.csv").exists():
                files[int(p.name[1:])] = (f"stage22/{k}/{p.name}", p / "emotion_vacus.csv")
        for p in sorted((s23 / k).glob("components_a*")):
            n = p.name.rsplit("_a", 1)[-1]
            if n.isdigit() and int(n) not in files and (p / "emotion_vacus.csv").exists():
                files[int(n)] = (f"stage23/{k}/{p.name}", p / "emotion_vacus.csv")
        if not files:
            continue
        adm = {}
        for n, (_, f) in sorted(files.items()):
            df = pd.read_csv(f)
            if "status" in df:
                df = df[df["status"] == "ok"]
            adm[n] = df.set_index("emotion")[DIMS].astype(float).reindex(emotions)
        out[k] = {"administrations": adm, "sources": {n: s for n, (s, _) in files.items()},
                  "mean": sum(adm.values()) / len(adm)}
    return out


def emotion_clusters() -> pd.Series | None:
    """The k = 6 emotion clusters of the confirmatory analysis (named), when the label file exists."""
    if not EMOTION_CLUSTERS.exists():
        return None
    lab = pd.read_csv(EMOTION_CLUSTERS, index_col=0).iloc[:, 0]
    try:
        from analysis.data_loader import get_cluster_labels
        names = get_cluster_labels()
    except Exception:  # noqa: BLE001 - the numeric label serves as well
        names = {}
    return lab.map(lambda c: names.get(int(c), f"cluster {int(c)}"))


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


# ── shared pieces ────────────────────────────────────────────────────────────

def family_index(cols: list[str], meta: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    fams = list(dict.fromkeys(meta.loc[cols, "family"]))
    return fams, np.array([fams.index(f) for f in meta.loc[cols, "family"]])


def cluster_path(leaves, meta: pd.DataFrame) -> np.ndarray:
    """Cluster within family, coded by its full path (cluster names may repeat across families)."""
    m = meta.loc[list(leaves)]
    return (m["family"].astype(str) + "/" + m["cluster"].astype(str)).values


def leaf_deviations(Y: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Emotion x leaf interaction within family: y - leaf mean - (family profile - family mean)."""
    fams, fi = family_index(list(Y.columns), meta)
    V = Y.values - Y.values.mean(0)
    for j in range(len(fams)):
        V[:, fi == j] -= V[:, fi == j].mean(1, keepdims=True)
    return pd.DataFrame(V, index=Y.index, columns=Y.columns)


# ── b: test-retest on the retest subsample ───────────────────────────────────

def retest_frame(d: dict, meta: pd.DataFrame) -> pd.DataFrame | None:
    """The retest cells of one model: emotion, leaf_id, family, cluster, x (administration 1), y (the
    retest), and for the readout the stated integers of both."""
    if "retest" not in d:
        return None
    r = d["retest"].copy()
    s1 = d["matrix"].rename_axis(columns="leaf_id").stack()
    idx = pd.MultiIndex.from_frame(r[["emotion", "leaf_id"]])
    f = pd.DataFrame({"emotion": r["emotion"].values, "leaf_id": r["leaf_id"].values,
                      "x": s1.reindex(idx).values.astype(float), "y": r["ecbss"].values.astype(float)})
    if "ecbss_stated" in r:
        lg = d["long"]
        st1 = lg[lg["pass_id"] == "a1"].set_index(["emotion", "leaf_id"])["ecbss_stated"]
        f["x_stated"] = st1.reindex(idx).values
        f["y_stated"] = r["ecbss_stated"].values
    f["family"] = meta.loc[f["leaf_id"], "family"].values
    f["cluster"] = cluster_path(f["leaf_id"], meta)
    return f.dropna(subset=["x", "y"]).reset_index(drop=True)


def mean_retest_frame(frames: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """The five-model mean on the retest cells that every model scored in both administrations."""
    if len(frames) < 2:
        return None
    keys = list(frames)
    common = None
    for f in frames.values():
        s = set(zip(f["emotion"], f["leaf_id"]))
        common = s if common is None else common & s
    if not common:
        return None
    base = frames[keys[0]]
    base = base[[(e, lf) in common for e, lf in zip(base["emotion"], base["leaf_id"])]][["emotion", "leaf_id", "family", "cluster"]]
    out = base.reset_index(drop=True).copy()
    for col in ("x", "y"):
        out[col] = np.mean([f.set_index(["emotion", "leaf_id"])[col].reindex(pd.MultiIndex.from_frame(out[["emotion", "leaf_id"]])).values
                            for f in frames.values()], axis=0)
    return out


def deviation_retest(f: pd.DataFrame, M1: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """Retest of the within-family emotion x leaf deviations on the retest cells: both administrations
    minus the same reference from the complete first administration (leaf mean over the other emotions,
    plus the emotion's family profile over the other leaves minus its mean), so that the reference never
    contains the cell itself."""
    E = M1.shape[0]
    fams, fi = family_index(list(M1.columns), meta)
    col_sum = M1.sum(0)
    fam_of = dict(zip(M1.columns, [fams[j] for j in fi]))
    nf = {f_: int((fi == j).sum()) for j, f_ in enumerate(fams)}
    fam_row_sum = pd.DataFrame({f_: M1.loc[:, fi == j].sum(1) for j, f_ in enumerate(fams)})
    fam_tot = {f_: float(M1.loc[:, fi == j].values.sum()) for j, f_ in enumerate(fams)}
    own = M1.rename_axis(columns="leaf_id").stack().reindex(pd.MultiIndex.from_frame(f[["emotion", "leaf_id"]])).values
    fam = np.array([fam_of[lf] for lf in f["leaf_id"]])
    n_f = np.array([nf[x] for x in fam], float)
    leaf_mean = (col_sum.reindex(f["leaf_id"]).values - own) / (E - 1)
    prof = (np.array([fam_row_sum.at[e, x] for e, x in zip(f["emotion"], fam)]) - own) / (n_f - 1)
    fmean = (np.array([fam_tot[x] for x in fam]) - own) / (E * n_f - 1)
    ref = leaf_mean + prof - fmean
    d1, d2 = f["x"].values - ref, f["y"].values - ref
    ok = np.isfinite(d1) & np.isfinite(d2) & (n_f > 1)
    if ok.sum() < 3:
        return {"n": int(ok.sum())}
    return {"n": int(ok.sum()), "pearson_r": float(stats.pearsonr(d1[ok], d2[ok])[0]),
            "icc21": icc_2(np.column_stack([d1[ok], d2[ok]]))[0]}


def _by(f: pd.DataFrame, col: str, min_n: int = 10) -> pd.DataFrame:
    rows = []
    for g, sub in f.groupby(col, sort=False):
        if len(sub) < min_n:
            continue
        ag = agreement(sub["x"].values, sub["y"].values)
        rows.append({col: g, "n_cells": len(sub), **{k: ag.get(k) for k in ("icc21", "icc31", "pearson_r", "sem", "sdc95",
                                                                             "sign_flip_share", "mean_abs_diff")}})
    return pd.DataFrame(rows)


def conclusion_retest(f: pd.DataFrame, comp1: pd.DataFrame, comp2: pd.DataFrame, meta: pd.DataFrame,
                      same_components: bool) -> dict:
    """The main mixed model refitted on the retest cells in each administration (each with its own
    V-A-C-U-S administration, as Stage 19), the Stage 19 stability statistics, and a difference model:
    the change between administrations regressed on the mean components (a slope of the difference is
    a change of that coefficient)."""
    Y1 = f.pivot_table(index="emotion", columns="leaf_id", values="x")
    Y2 = f.pivot_table(index="emotion", columns="leaf_id", values="y")
    fit1 = main_model(Y1, comp1, meta, nonparametric=False)
    fit2 = main_model(Y2, comp2, meta, nonparametric=False)
    keys = ["intercept"] + DIMS
    v1 = np.array([fit1["fixed"][k]["estimate"] for k in keys])
    v2 = np.array([fit2["fixed"][k]["estimate"] for k in keys])
    se1 = np.array([fit1["fixed"][k]["se"] for k in keys])
    diff = main_model(Y2 - Y1, (comp1 + comp2) / 2, meta, nonparametric=False)
    return {"administration_1": fit1, "administration_2": fit2, "same_components_in_both": same_components,
            "max_abs_delta": float(np.max(np.abs(v1 - v2))), "mean_abs_delta": float(np.mean(np.abs(v1 - v2))),
            "pearson_r_coefficients": float(np.corrcoef(v1[1:], v2[1:])[0, 1]) if np.std(v1[1:]) > 0 and np.std(v2[1:]) > 0 else None,
            "sign_agreement": float(np.mean(np.sign(v1[1:]) == np.sign(v2[1:]))),
            "all_within_administration_1_ci": bool(np.all(np.abs(v1 - v2) <= 1.96 * se1)),
            "significance_agreement": float(np.mean([(fit1["fixed"][d]["p"] < 0.05) == (fit2["fixed"][d]["p"] < 0.05)
                                                      for d in DIMS])),
            "difference_model": {d: diff["fixed"][d] for d in DIMS}}


def components_retest(comps: dict) -> tuple[dict, pd.DataFrame]:
    """Retest of the V-A-C-U-S ratings: administrations 1 and 2 of each model, and of the five-model mean."""
    res, rows = {}, []
    pairs = {k: (c["administrations"][1], c["administrations"][2]) for k, c in comps.items()
             if 1 in c["administrations"] and 2 in c["administrations"]}
    if len(pairs) == len(comps) and len(pairs) > 1:
        pairs[MEAN] = (sum(p[0] for p in pairs.values()) / len(pairs), sum(p[1] for p in pairs.values()) / len(pairs))
    for k, (a, b) in pairs.items():
        ok = a.index[a.notna().all(1) & b.reindex(a.index).notna().all(1)]
        res[k] = {"overall": agreement(a.loc[ok, DIMS].values.ravel(), b.loc[ok, DIMS].values.ravel()),
                  "by_component": {d: agreement(a.loc[ok, d].values, b.loc[ok, d].values) for d in DIMS},
                  "sources": {n: comps[k]["sources"][n] for n in (1, 2)} if k in comps else "mean of the models"}
        for d, ag in [("all", res[k]["overall"])] + list(res[k]["by_component"].items()):
            rows.append({"target": k, "component": d, **{x: ag.get(x) for x in ("n", "icc21", "icc31", "pearson_r", "sem",
                                                                                "sdc95", "mean_abs_diff")}})
    return res, pd.DataFrame(rows)


# ── c: agreement of the five models ──────────────────────────────────────────

def section_c(mats: dict[str, pd.DataFrame], meta: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    keys = list(mats)
    X = np.column_stack([mats[k].values.ravel() for k in keys])
    ok = np.isfinite(X).all(1)
    X = X[ok]
    icc21, icc2k = icc_2(X)
    R = np.corrcoef(X.T)
    res = {"models": keys, "n_cells": int(ok.sum()), "icc21": icc21, f"icc2{len(keys)}": icc2k,
           "pairwise_r": pd.DataFrame(R, index=keys, columns=keys).round(4).to_dict(),
           "pairwise_r_range": [float(R[np.triu_indices(len(keys), 1)].min()), float(R[np.triu_indices(len(keys), 1)].max())],
           "r_with_mean_of_others": {k: float(stats.pearsonr(X[:, j], np.delete(X, j, 1).mean(1))[0])
                                     for j, k in enumerate(keys)}}
    dev = np.column_stack([leaf_deviations(mats[k], meta).values.ravel() for k in keys])
    res["icc21_leaf_deviations"], res[f"icc2{len(keys)}_leaf_deviations"] = icc_2(dev)
    return res, pd.DataFrame(R, index=keys, columns=keys)


# ── d: leaf to family ────────────────────────────────────────────────────────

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


# ── e: components at leaf level ──────────────────────────────────────────────

def _partial_spearman(yb: np.ndarray, Xe: np.ndarray, j: int) -> tuple[float, float, int]:
    """Partial Spearman correlation of y with column j of Xe given the other columns (Pearson on ranks)."""
    R = np.column_stack([stats.rankdata(Xe[:, i]) for i in range(Xe.shape[1])])
    ry = stats.rankdata(yb)
    others = np.column_stack([np.ones(len(ry)), np.delete(R, j, 1)])
    res_y = ry - others @ np.linalg.lstsq(others, ry, rcond=None)[0]
    res_x = R[:, j] - others @ np.linalg.lstsq(others, R[:, j], rcond=None)[0]
    rho = float(np.corrcoef(res_y, res_x)[0, 1])
    df = len(ry) - 2 - (Xe.shape[1] - 1)
    t = rho * math.sqrt(df / max(1e-12, 1 - rho ** 2))
    return rho, float(2 * stats.t.sf(abs(t), df)), df


def main_model(Y: pd.DataFrame, vac: pd.DataFrame, meta: pd.DataFrame, rng=None, n_perm: int = 0,
               nonparametric: bool = True) -> dict:
    """The main mixed model of the manuscript: ECBSS(e,l) = b0 + sum_d b_d z_d(e) + u_e + v_f(l) + w_c(l)
    + x_l + e_el, with the five components standardised over the emotions (coefficients in ECBSS points
    per SD), a random intercept for emotion crossed with nested random intercepts for family, cluster
    within family and leaf within cluster. Works on incomplete matrices (the retest subsample).

    Non-parametric checks per coefficient (nonparametric=True): the same model on normal scores of the
    ranks (cells over all cells, components over the emotions); the partial Spearman correlation of the
    emotion means with each component given the other four; and, for complete matrices, an emotion-level
    Freedman-Lane permutation test of the t statistic. With a complete matrix the GLS slopes of the
    components equal the OLS slopes of the emotion means (every emotion mean contains the same average
    of the leaf, cluster and family effects), so the emotion-level tests target the same coefficients."""
    emos = [e for e in Y.index if e in vac.index and np.isfinite(vac.loc[e, DIMS].astype(float).values).all()]
    Yv = Y.loc[emos]
    Xr = vac.loc[emos, DIMS].astype(float)
    sd = Xr.std(ddof=0).replace(0, np.nan)
    Zs = (Xr - Xr.mean()) / sd
    long = Yv.rename_axis(index="emotion", columns="leaf_id").stack().dropna()
    e_idx = long.index.get_level_values(0).values
    l_idx = long.index.get_level_values(1).values
    y = long.values.astype(float)
    X = np.column_stack([np.ones(len(y)), Zs.loc[e_idx].values])
    fac = {"emotion": e_idx, "family": meta.loc[l_idx, "family"].values, "cluster": cluster_path(l_idx, meta),
           "leaf": l_idx}
    fit = crossed_reml(y, X, fac, ["intercept"] + DIMS)
    sdy = float(y.std())
    res: dict = {"n_cells": int(len(y)), "n_emotions": int(len(set(e_idx))), "n_leaves": int(len(set(l_idx))),
                 "n_families": int(len(set(fac["family"]))), "n_clusters": int(len(set(fac["cluster"]))),
                 "complete_matrix": bool(Yv.notna().all().all()), "y_sd": sdy,
                 "fixed": {k: {**term(fit, k), "standardised": term(fit, k)["estimate"] / sdy if sdy > 0 else None}
                           for k in ["intercept"] + DIMS},
                 "variance": fit["variance"], "variance_share": shares(fit["variance"]), "converged": fit["converged"]}
    if not nonparametric:
        return res
    yr = normal_scores(y)
    Zr = pd.DataFrame({d: normal_scores(Xr[d].values) for d in DIMS}, index=Xr.index)
    fr = crossed_reml(yr, np.column_stack([np.ones(len(yr)), Zr.loc[e_idx].values]), fac, ["intercept"] + DIMS)
    res["rank_based"] = {"fixed": {d: term(fr, d) for d in DIMS}, "variance_share": shares(fr["variance"]),
                         "note": "normal scores of the ranks: cells over all cells, components over the emotions"}
    ybar = Yv.mean(axis=1).values
    Xe = Xr.values
    res["spearman_partial"] = {}
    for j, d in enumerate(DIMS):
        rho, p, df = _partial_spearman(ybar, Xe, j)
        res["spearman_partial"][d] = {"rho": rho, "p": p, "df": df}
    if n_perm and res["complete_matrix"] and rng is not None:
        Xo = np.column_stack([np.ones(len(ybar)), Zs.values])
        n, p = Xo.shape

        def ols_t(yv, Xm, j):
            b, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
            r = yv - Xm @ b
            s2 = r @ r / (len(yv) - Xm.shape[1])
            cov = s2 * np.linalg.inv(Xm.T @ Xm)
            return b[j] / math.sqrt(cov[j, j]), b
        perm = {}
        _, b_ols = ols_t(ybar, Xo, 1)
        res["emotion_means_ols_minus_gls_max_abs"] = float(np.max(np.abs(b_ols[1:] - fit["_beta"][1:])))
        for j, d in enumerate(DIMS, 1):
            t_obs, _ = ols_t(ybar, Xo, j)
            red = np.delete(Xo, j, 1)
            br = np.linalg.lstsq(red, ybar, rcond=None)[0]
            fitted, resid = red @ br, ybar - red @ br
            null = np.array([ols_t(fitted + resid[rng.permutation(n)], Xo, j)[0] for _ in range(n_perm)])
            perm[d] = {"t": float(t_obs), "p": float((1 + (np.abs(null) >= abs(t_obs)).sum()) / (n_perm + 1)),
                       "n_perm": int(n_perm)}
        res["permutation_freedman_lane"] = perm
    return res


def _hat_q(X: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(X)
    return q


def section_e(Y: pd.DataFrame, vac: pd.DataFrame, meta: pd.DataFrame, rng, n_perm: int = N_PERM,
              n_folds: int = N_FOLDS, reml: bool = True) -> tuple[dict, dict[str, pd.DataFrame]]:
    """RQ4. Component models at leaf level with family-specific slopes (standardised: per SD of the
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
        lv = np.tile(np.arange(L), E)
        fit = crossed_reml(y, np.column_stack(Xfix), {"emotion": np.repeat(np.arange(E), L),
                                                     "cluster": np.tile(cluster_path(cols, meta), E), "leaf": lv}, names)
        res["crossed_random_intercepts"] = {"n": n, "variance": fit["variance"], "converged": fit["converged"],
                                            "variance_share": shares(fit["variance"]),
                                            "model": "family-specific intercepts and slopes; random intercepts for "
                                                     "emotion, cluster within family and leaf within cluster"}
        for r in slope_rows:
            nm = f"{r['component']}|{r['family']}"
            r["beta_reml"], r["se_reml"] = fit["beta"][nm], fit["se"][nm]
    tables["component_slopes"] = pd.DataFrame(slope_rows)
    return res, tables


# ── f: near-duplicate pairs ──────────────────────────────────────────────────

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
    if P.empty:
        return {"available": False, "reason": "no flagged pair among the leaves of this taxonomy"}, pd.DataFrame()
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
        fa, fb = fam[r.leaf_a], fam[r.leaf_b]
        base = [(x, z) for x in by_fam[fa] for z in by_fam[fb]
                if x != z and frozenset((cols[x], cols[z])) not in listed and (fa != fb or x < z)]
        bx, bz = np.array([b[0] for b in base]), np.array([b[1] for b in base])
        row = {"leaf_a": r.leaf_a, "leaf_b": r.leaf_b, "relation": r.relation, "same_family": fa == fb,
               "baseline_n": len(base)}
        for k, M in S.items():
            v, bv = float(M[ia, ib]), M[bx, bz]
            row.update({k: v, f"{k}_baseline_mean": float(np.nanmean(bv)), f"{k}_percentile": float(np.mean(bv < v))})
        rows.append(row)
    df = pd.DataFrame(rows)
    res: dict = {"available": True, "statistics": {k: F_STATS[k] for k in S},
                 "headline": "r_leaf_deviation" if "r_leaf_deviation" in S else "neg_mean_abs_diff"}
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


# ── g: randomisation checks ──────────────────────────────────────────────────

def add_context(long: pd.DataFrame) -> pd.DataFrame:
    """Batch-mate context per scored value, from independent passes only: the mean over the call's
    other items of their cell value in the other passes, minus the mean of the emotion's other
    cells in those passes (zero in expectation under random batching, whatever the cell values).
    Defined only where every item of the call has a value from another pass (for a model with one
    full pass and the retest subsample: the retest calls)."""
    lg = long.copy()
    g = lg.groupby(["emotion", "leaf_id"])["ecbss"]
    lg["cell_n"] = g.transform("size")
    lg["cell_mean"] = g.transform("mean")
    lg["dev"] = lg["ecbss"] - lg["cell_mean"]
    multi = lg["cell_n"] >= 2
    lg["ctx"] = np.nan
    if not multi.any():
        return lg
    lg["indep"] = np.where(multi, (lg["cell_mean"] * lg["cell_n"] - lg["ecbss"]) / (lg["cell_n"] - 1).clip(lower=1), np.nan)
    gc = lg.groupby("call_id")["indep"]
    cs, cn, csize = gc.transform("sum"), gc.transform("count"), gc.transform("size")
    ge = lg.groupby(["pass_id", "emotion"])["indep"]
    es, en = ge.transform("sum"), ge.transform("count")
    full = multi & (cn == csize) & (cn > 1) & (en > 1)
    lg.loc[full, "ctx"] = ((cs - lg["indep"]) / (cn - 1) - (es - lg["indep"]) / (en - 1))[full]
    return lg


def section_g(long: pd.DataFrame, max_size: int | None = None) -> tuple[dict, pd.DataFrame]:
    """Position, batch size and batch-mate context, on the score and on the within-cell deviation.

    Position and batch size: emotion, leaf and call random intercepts (a shift shared by the items of
    a call is a variance component). Batch-mate context: emotion and leaf random intercepts without
    the call intercept, cluster-robust standard errors by emotion (calls are nested in emotions), on the
    values whose call has context. The leave-one-out mate mean is unbiased over random batchings but,
    within one call, lower for the item with the higher own value; a model that compares items within
    calls would turn that into a spurious negative effect. The within-cell deviation uses the cells with
    two or more passes (for a model with one full pass: the retest cells)."""
    lg = add_context(long)
    max_size = max_size or int(lg["batch_size"].max())
    lg["position_c"] = lg["position"] - lg["position"].mean()
    lg["largest_batch"] = (lg["batch_size"] == max_size).astype(float)
    passes = sorted(lg["pass_id"].unique())
    design = ["position_c"] + (["largest_batch"] if lg["largest_batch"].nunique() > 1 else [])
    res: dict = {"n_values": int(len(lg)), "passes": passes, "max_batch_size": max_size,
                 "n_calls": int(lg["call_id"].nunique()), "n_values_with_context": int(lg["ctx"].notna().sum())}
    fac = {"emotion": lg["emotion"].values, "leaf": lg["leaf_id"].values}
    pass_cols = [np.ones(len(lg))] + [(lg["pass_id"] == p).astype(float).values for p in passes[1:]]
    pn = ["intercept"] + [f"pass|{p}" for p in passes[1:]]
    X = np.column_stack(pass_cols + [lg[q].values for q in design])
    fit = crossed_reml(lg["ecbss"].values, X, fac, pn + design, absorb=("call", lg["call_id"].values))
    res["score"] = {"terms": {q: term(fit, q) for q in design}, "variance": fit["variance"],
                    "converged": fit["converged"], "model": "emotion, leaf and call random intercepts"}
    cx = lg[lg["ctx"].notna()]
    if len(cx) >= 50 and cx["ctx"].std() > 0:
        cp = sorted(cx["pass_id"].unique())
        Xc = np.column_stack([np.ones(len(cx))] + [(cx["pass_id"] == p).astype(float).values for p in cp[1:]]
                             + [cx[q].values for q in design + ["ctx"]])
        names = ["intercept"] + [f"pass|{p}" for p in cp[1:]] + design + ["ctx"]
        dsg = [q for q in design if cx[q].nunique() > 1]
        if len(dsg) < len(design):                                        # a term without variation on this subset
            Xc = np.column_stack([np.ones(len(cx))] + [(cx["pass_id"] == p).astype(float).values for p in cp[1:]]
                                 + [cx[q].values for q in dsg + ["ctx"]])
            names = ["intercept"] + [f"pass|{p}" for p in cp[1:]] + dsg + ["ctx"]
        fc = crossed_reml(cx["ecbss"].values, Xc, {"emotion": cx["emotion"].values, "leaf": cx["leaf_id"].values},
                          names, cluster=cx["emotion"].values)
        res["score"]["terms"]["ctx"] = term(fc, "ctx", robust=True)
        res["score"]["ctx_model"] = (f"emotion and leaf random intercepts; cluster-robust SE by emotion; "
                                     f"{len(cx):,} values with context")
    else:
        res["score"]["ctx_note"] = ("batch-mate context not estimable: it needs an independent pass for every batch-mate, "
                                    "and a retest call holds all retest leaves of its emotion, so its context is the "
                                    "emotion mean itself (one full pass per model; the sampled coders have k passes)")
    w = lg[lg["cell_n"] >= 2].copy()
    if len(w) >= 50:
        cell = w.groupby(["emotion", "leaf_id"])
        has_ctx = w["ctx"].notna().all() and w["ctx"].std() > 0
        terms_w = [q for q in design if w[q].nunique() > 1] + (["ctx"] if has_ctx else [])
        pv = {q: (w[q] - cell[q].transform("mean")).values for q in terms_w}
        Xw = np.column_stack([np.ones(len(w))] + [pv[q] for q in terms_w])
        fw_fac = {"emotion": w["emotion"].values, "leaf": w["leaf_id"].values}
        # deviations sum to zero within a cell, so rows of a cell are not independent: every term with
        # cluster-robust SEs by emotion (cells and calls are nested in emotions)
        fit_w = crossed_reml(w["dev"].values, Xw, fw_fac, ["intercept"] + terms_w, cluster=w["emotion"].values)
        res["within_cell_deviation"] = {"terms": {q: term(fit_w, q, robust=True) for q in terms_w},
                                        "variance": fit_w["variance"], "converged": fit_w["converged"],
                                        "n_values": int(len(w)),
                                        "model": "within-cell deviation on within-cell centred predictors; emotion and "
                                                 "leaf random intercepts; cluster-robust SE by emotion"}
        # batch (call) shift: a shift shared by a call's items enters the deviation scaled by (1 - 1/k)
        fv = crossed_reml(w["dev"].values, Xw, fw_fac, ["intercept"] + terms_w, absorb=("call", w["call_id"].values))
        k_ = float(w["cell_n"].median())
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


# ── h: analytical benchmark ──────────────────────────────────────────────────

LEVEL_PARTS = ["emotion", "family_main", "family_x_emotion", "cluster_main", "cluster_x_emotion",
               "leaf_main", "leaf_x_emotion"]


def l1_weights(W: pd.DataFrame) -> pd.DataFrame:
    """Leaf weights divided by their L1 norm (sum of absolute values over the five components)."""
    Wv = W[DIMS].astype(float)
    return Wv.div(np.maximum(Wv.abs().sum(1), 1e-9), axis=0)


def analytic_matrix(vac: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    """E(e, l) = sum_d component(e, d) w~(l, d), clipped to [-1000, +1000]: the analytical ECBSS of
    src/analysis/ecbss_scorer.compute_analytical_ecbss with leaf weights instead of family weights."""
    E = vac[DIMS].astype(float).values @ l1_weights(W).values.T
    return pd.DataFrame(np.clip(E, -1000, 1000), index=vac.index, columns=W.index)


def level_parts(Y: pd.DataFrame, meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Orthogonal decomposition of an emotion x leaf matrix by taxonomy level: Y - grand mean = emotion
    (row mean) + family (family mean - row mean) + cluster (cluster mean - family mean) + leaf (cell -
    cluster mean), within every emotion; each of the last three split into its main effect (the mean over
    emotions) and its interaction with the emotion. The seven parts are mutually orthogonal."""
    V = Y.values.astype(float)
    mu = V.mean()
    fam = meta.loc[Y.columns, "family"].values
    clu = cluster_path(Y.columns, meta)

    def gmean(labels):
        out = np.empty_like(V)
        for g in pd.unique(labels):
            idx = labels == g
            out[:, idx] = V[:, idx].mean(1, keepdims=True)
        return out
    row = V.mean(1, keepdims=True)
    F, C = gmean(fam), gmean(clu)
    parts = {"family": F - row, "cluster": C - F, "leaf": V - C}
    out = {"emotion": np.broadcast_to(row - mu, V.shape).copy()}
    for lev, P in parts.items():
        main = P.mean(0, keepdims=True)
        out[f"{lev}_main"] = np.broadcast_to(main, V.shape).copy()
        out[f"{lev}_x_emotion"] = P - main
    return out


def convergence(D: pd.DataFrame, Eh: pd.DataFrame, meta: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The analytical prediction against the direct scores, overall and per taxonomy level: the share of
    each matrix's variance at the level, the correlation of the two parts, and the level's share of the
    total cross-product (the shares sum to 1, so they decompose the overall covariance)."""
    cols = [c for c in D.columns if c in Eh.columns and Eh[c].notna().any()]
    rows_ = [e for e in D.index if e in Eh.index]
    D, Eh = D.loc[rows_, cols], Eh.loc[rows_, cols]
    keep = np.isfinite(D.values).all(1) & np.isfinite(Eh.values).all(1)
    D, Eh = D.loc[keep], Eh.loc[keep]
    rows_ = list(D.index)
    pD, pE = level_parts(D, meta), level_parts(Eh, meta)
    dc, ec = D.values - D.values.mean(), Eh.values - Eh.values.mean()
    ssD, ssE, cross = float((dc ** 2).sum()), float((ec ** 2).sum()), float((dc * ec).sum())
    out_rows = []
    for k in LEVEL_PARTS:
        a, b = pD[k], pE[k]
        sa, sb, sx = float((a ** 2).sum()), float((b ** 2).sum()), float((a * b).sum())
        out_rows.append({"part": k, "share_of_direct_variance": sa / ssD if ssD else None,
                         "share_of_analytical_variance": sb / ssE if ssE else None,
                         "r": sx / math.sqrt(sa * sb) if sa > 0 and sb > 0 else None,
                         "share_of_cross_product": sx / cross if cross else None})
    levels = {}
    for lev, ks in (("emotion", ["emotion"]), ("family", ["family_main", "family_x_emotion"]),
                    ("cluster", ["cluster_main", "cluster_x_emotion"]), ("leaf", ["leaf_main", "leaf_x_emotion"])):
        a = sum(pD[k] for k in ks)
        b = sum(pE[k] for k in ks)
        sa, sb, sx = float((a ** 2).sum()), float((b ** 2).sum()), float((a * b).sum())
        levels[lev] = {"share_of_direct_variance": sa / ssD if ssD else None,
                       "share_of_analytical_variance": sb / ssE if ssE else None,
                       "r": sx / math.sqrt(sa * sb) if sa > 0 and sb > 0 else None,
                       "share_of_cross_product": sx / cross if cross else None}
    x, y = D.values.ravel(), Eh.values.ravel()
    lin = 2 * np.cov(x, y, ddof=0)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)
    res = {"n_emotions": len(rows_), "n_leaves": len(cols), "r": cross / math.sqrt(ssD * ssE) if ssD and ssE else None,
           "lin_ccc": float(lin), "mean_direct_minus_analytical": float((x - y).mean()),
           "rmse": float(np.sqrt(((x - y) ** 2).mean())), "levels": levels,
           "parts": {r["part"]: {k: v for k, v in r.items() if k != "part"} for r in out_rows},
           "orthogonality_max_abs_relative": float(max(abs(float((pD[a] * pD[b]).sum())) / ssD
                                                     for i, a in enumerate(LEVEL_PARTS) for b in LEVEL_PARTS[i + 1:]))}
    return res, pd.DataFrame(out_rows)


def weights_agreement(weights: dict[str, pd.DataFrame]) -> dict:
    keys = list(weights)
    leaves = sorted(set.intersection(*[set(w.index) for w in weights.values()]))
    res: dict = {"models": keys, "n_leaves": len(leaves), "by_component": {}}
    for d in DIMS + ["all"]:
        cols = DIMS if d == "all" else [d]
        X = np.column_stack([weights[k].loc[leaves, cols].values.ravel() for k in keys])
        i21, i2k = icc_2(X) if len(keys) > 1 else (float("nan"), float("nan"))
        R = np.corrcoef(X.T) if len(keys) > 1 else np.array([[1.0]])
        res["by_component"][d] = {"icc21": i21, f"icc2{len(keys)}": i2k,
                                  "pairwise_r_median": float(np.median(R[np.triu_indices(len(keys), 1)])) if len(keys) > 1 else None}
    return res


# ── main ─────────────────────────────────────────────────────────────────────

def _fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def run_analysis(s23: Path = S23_OUT, s22: Path = S22_OUT, out: Path = AN, n_perm: int = N_PERM) -> dict:
    rng = np.random.default_rng(SEED)
    data = load_stage23(s23)
    if not data:
        raise SystemExit(f"no assembled Stage 23 outputs under {s23}")
    keys = list(data)
    meta = leaf_meta(data)
    ref = data[keys[0]]["matrix"]
    emotions, leaves = list(ref.index), list(ref.columns)
    fams = list(dict.fromkeys(meta.loc[leaves, "family"]))
    s22d = load_stage22(s22, keys, emotions, fams)
    comps = load_components(s22, s23, keys, emotions)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "matrices").mkdir(parents=True, exist_ok=True)
    res: dict = {"design": "no model has a special role; every main analysis uses the five-model mean",
                 "models": keys, "labels": {**{k: data[k]["label"] for k in keys}, MEAN: "Five-model mean"},
                 "stage22_family_administrations": {k: v["administrations"] for k, v in s22d.items()},
                 "component_sources": {k: c["sources"] for k, c in comps.items()}}

    # a: matrices; the five-model mean is the main target of every analysis
    mats = {k: data[k]["matrix"].reindex(index=emotions, columns=leaves) for k in keys}
    for k in keys:
        mats[k].round(2).to_csv(out / "matrices" / f"{k}.csv")
    mean_mat = sum(mats.values()) / len(mats) if len(mats) > 1 else None
    targets = ({MEAN: mean_mat} if mean_mat is not None else {}) | mats
    if mean_mat is not None:
        mean_mat.round(2).to_csv(out / "matrices" / f"{MEAN}.csv")
    res["a_matrices"] = {k: {"shape": list(Y.shape), "complete": bool(Y.notna().all().all())} for k, Y in targets.items()}
    vac = {k: c["mean"] for k, c in comps.items()}
    if len(vac) == len(keys) and len(keys) > 1:
        vac[MEAN] = sum(vac[k] for k in keys) / len(keys)

    # b: test-retest on the retest subsample
    frames = {k: f for k in keys if (f := retest_frame(data[k], meta)) is not None}
    mf = mean_retest_frame(frames) if len(frames) == len(keys) else None
    if mf is not None:
        frames = {MEAN: mf} | frames
    res["b_retest"], inst_rows, fam_rows, clu_rows, emo_rows, conc_rows = {}, [], [], [], [], []
    ecl = emotion_clusters()
    err = {}
    for k, f in frames.items():
        r: dict = {"n_cells": int(len(f)), "n_emotions": int(f["emotion"].nunique()),
                   "n_leaves": int(f["leaf_id"].nunique()), "instrument": agreement(f["x"].values, f["y"].values)}
        if "x_stated" in f and f["x_stated"].notna().all():
            r["stated_integers"] = agreement(f["x_stated"].values, f["y_stated"].values)
        err[k] = float(np.mean((f["x"].values - f["y"].values) ** 2) / 2)
        r["error_variance_per_cell"] = err[k]
        r["leaf_deviations"] = deviation_retest(f, targets[k], meta)
        for tab, col, src in ((fam_rows, "family", f), (clu_rows, "cluster", f)):
            tab.append(_by(src, col).assign(target=k))
        if ecl is not None:
            emo_rows.append(_by(f.assign(emotion_cluster=f["emotion"].map(ecl)), "emotion_cluster").assign(target=k))
        ck = k if k in comps else None
        if k == MEAN and all(1 in comps[x]["administrations"] for x in keys if x in comps) and len(comps) == len(keys):
            c1 = sum(comps[x]["administrations"][1] for x in keys) / len(keys)
            have2 = all(2 in comps[x]["administrations"] for x in keys)
            c2 = sum(comps[x]["administrations"][2] for x in keys) / len(keys) if have2 else c1
            r["conclusion"] = conclusion_retest(f, c1, c2, meta, not have2)
        elif ck is not None:
            a = comps[ck]["administrations"]
            r["conclusion"] = conclusion_retest(f, a[min(a)], a.get(2, a[min(a)]), meta, 2 not in a)
        if "conclusion" in r:
            for adm in ("administration_1", "administration_2"):
                for t, tv in r["conclusion"][adm]["fixed"].items():
                    conc_rows.append({"target": k, "administration": adm, "term": t, "estimate": tv["estimate"],
                                      "se": tv["se"], "p": tv["p"]})
        inst_rows.append({"target": k, **{x: r["instrument"].get(x) for x in ("n", "icc21", "icc31", "pearson_r", "sem", "sdc95",
                                                                             "sign_flip_share", "mean_abs_diff")},
                          "leaf_deviation_r": r["leaf_deviations"].get("pearson_r")})
        res["b_retest"][k] = r
    if inst_rows:
        pd.DataFrame(inst_rows).to_csv(out / "tables/retest_instrument.csv", index=False)
        pd.concat(fam_rows).to_csv(out / "tables/retest_by_family.csv", index=False)
        pd.concat(clu_rows).to_csv(out / "tables/retest_by_cluster.csv", index=False)
        if emo_rows:
            pd.concat(emo_rows).to_csv(out / "tables/retest_by_emotion_cluster.csv", index=False)
        if conc_rows:
            pd.DataFrame(conc_rows).to_csv(out / "tables/retest_conclusion.csv", index=False)
    res["b_components_retest"], ctab = components_retest(comps)
    if len(ctab):
        ctab.to_csv(out / "tables/components_retest.csv", index=False)

    # c: agreement of the five models
    if len(mats) > 1:
        res["c_agreement"], pr = section_c(mats, meta)
        pr.round(4).to_csv(out / "tables/model_pairwise_r.csv")

    # d, e, f: the five-model mean first, then every model
    pairs = load_pairs() if PAIRS.exists() or (REVIEW.exists() and DEFS.exists()) else pd.DataFrame(
        columns=["leaf_a", "leaf_b", "relation", "flagged_overlap"])
    d_rows, r2_rows, slope_rows, f_rows, mm_rows, vc_rows = [], [], [], [], [], []
    res["d_leaf_to_family"], res["e_main_model"], res["e_components"], res["f_near_duplicates"] = {}, {}, {}, {}
    for k, Y in targets.items():
        if k == MEAN:
            fam22 = [s22d[x]["family"] for x in keys if x in s22d]
            fam22 = sum(fam22) / len(fam22) if len(fam22) == len(keys) else None
        else:
            fam22 = s22d.get(k, {}).get("family")
        dres, dtab = section_d(Y, fam22, meta, err.get(k))
        res["d_leaf_to_family"][k] = dres
        d_rows.append(dtab.assign(target=k))
        if k in vac:
            mm = main_model(Y, vac[k], meta, rng, n_perm=n_perm)
            res["e_main_model"][k] = mm
            for t, tv in mm["fixed"].items():
                mm_rows.append({"target": k, "term": t, **{x: tv[x] for x in ("estimate", "se", "z", "p", "standardised")},
                                "ci_low": tv["ci95"][0], "ci_high": tv["ci95"][1],
                                "rank_based_estimate": (mm.get("rank_based", {}).get("fixed", {}).get(t) or {}).get("estimate"),
                                "rank_based_p": (mm.get("rank_based", {}).get("fixed", {}).get(t) or {}).get("p"),
                                "spearman_partial_rho": (mm.get("spearman_partial", {}).get(t) or {}).get("rho"),
                                "spearman_partial_p": (mm.get("spearman_partial", {}).get(t) or {}).get("p"),
                                "freedman_lane_p": (mm.get("permutation_freedman_lane", {}).get(t) or {}).get("p")})
            for lev, v in mm["variance"].items():
                vc_rows.append({"target": k, "level": lev, "variance": v, "share": mm["variance_share"][lev]})
            eres, etabs = section_e(Y, vac[k], meta, rng, n_perm=n_perm)
            res["e_components"][k] = eres
            r2_rows.append(etabs["component_r2"].assign(target=k))
            slope_rows.append(etabs["component_slopes"].assign(target=k))
        fres, ftab = section_f(Y, meta, pairs)
        res["f_near_duplicates"][k] = fres
        if len(ftab):
            f_rows.append(ftab.assign(target=k))
    pd.concat(d_rows).to_csv(out / "tables/leaf_to_family_by_family.csv", index=False)
    if mm_rows:
        pd.DataFrame(mm_rows).to_csv(out / "tables/main_model_coefficients.csv", index=False)
        pd.DataFrame(vc_rows).to_csv(out / "tables/main_model_variance_components.csv", index=False)
    if r2_rows:
        pd.concat(r2_rows).to_csv(out / "tables/component_r2_by_family.csv", index=False)
        pd.concat(slope_rows).to_csv(out / "tables/component_slopes_by_family.csv", index=False)
        pd.DataFrame([{"target": k, **{f"cv_r2_{s}": v for s, v in e["cv_r2"].items()},
                       "r2_within_five_components": e["r2_within_five_components"],
                       "r2_within_valence_only": e["r2_within_valence_only"],
                       "r2_within_leaf_specific_slopes": e["r2_within_leaf_specific_slopes"],
                       **{f"perm_p_{d}": e["permutation"][d]["p"] for d in e["permutation"]},
                       **{f"perm_delta_r2_{d}": e["permutation"][d]["delta_r2_within"] for d in e["permutation"]}}
                      for k, e in res["e_components"].items()]).to_csv(out / "tables/component_summary.csv", index=False)
        e0 = res["e_components"].get(MEAN) or next(iter(res["e_components"].values()))
        pd.DataFrame(e0["component_correlations"]).assign(VIF=pd.Series(e0["vif"])).to_csv(
            out / "tables/component_correlations_vif.csv")
    if f_rows:
        pd.concat(f_rows).to_csv(out / "tables/near_duplicate_pairs_agreement.csv", index=False)

    # g: randomisation checks and within-cell agreement, per model
    res["g_randomisation"], g_rows, wc = {}, [], {}
    for k in keys:
        gres, gtab = section_g(data[k]["long"])
        res["g_randomisation"][k] = gres
        g_rows.append(gtab.assign(model=k))
        if data[k]["readout"] == "sample_mean" and "cells" in data[k]:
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

    # h: analytical benchmark from the leaf sensitivity weights
    weights = {k: data[k]["weights"].reindex(leaves) for k in keys if "weights" in data[k]}
    res["h_analytical"] = {}
    if weights:
        an = {k: analytic_matrix(vac[k].reindex(emotions), weights[k]) for k in weights if k in vac}
        for k, A in an.items():
            A.round(2).to_csv(out / "matrices" / f"analytical_{k}.csv")
        h_targets = {}
        if len(an) == len(keys) and len(keys) > 1:
            h_targets[MEAN] = sum(an.values()) / len(an)
            h_targets[MEAN].round(2).to_csv(out / "matrices" / f"analytical_{MEAN}.csv")
            wm = sum(weights.values()) / len(weights)
            wm.rename_axis("leaf_id").round(3).to_csv(out / "tables/leaf_weights_five_model_mean.csv")
            h_targets[f"{MEAN}_pooled_inputs"] = analytic_matrix(vac[MEAN].reindex(emotions), wm)
        h_targets.update(an)
        h_rows = []
        for k, A in h_targets.items():
            D = targets[MEAN if k.startswith(MEAN) else k]
            cres, ctab2 = convergence(D, A, meta)
            res["h_analytical"][k] = cres
            h_rows.append(ctab2.assign(target=k))
        pd.concat(h_rows).to_csv(out / "tables/analytical_convergence.csv", index=False)
        if len(weights) > 1:
            res["h_weights_agreement"] = weights_agreement(weights)
    (out / "leaf_results.json").write_text(json.dumps(_clean(res), indent=2, default=_json))
    (out / "results.md").write_text(results_md(res))
    return res


def results_md(res: dict) -> str:
    L = ["# Stage 23: leaf-level ECBSS, results", "",
         "Generated by `src/reliability/10_leaf_analysis.py` from the assembled outputs; details in `leaf_results.json` "
         "and `tables/`. No model has a special role: the main analyses use the five-model mean; every model is also "
         "reported alone.", ""]
    lab = res["labels"]
    L += ["## a. Matrices", ""]
    for k, v in res["a_matrices"].items():
        L.append(f"- {lab.get(k, k)}: {v['shape'][0]} x {v['shape'][1]}, {'complete' if v['complete'] else 'incomplete'}")
    L += ["", "## b. Test-retest on the retest subsample", ""]
    b = res.get("b_retest") or {}
    if b:
        L += ["| Target | cells | ICC(2,1) | ICC(3,1) | r | SEM | SDC | sign changes | leaf-deviation r |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k, r in b.items():
            i = r["instrument"]
            L.append(f"| {lab.get(k, k)} | {r['n_cells']:,} | {_fmt(i.get('icc21'))} | {_fmt(i.get('icc31'))} | "
                     f"{_fmt(i.get('pearson_r'))} | {_fmt(i.get('sem'), 1)} | {_fmt(i.get('sdc95'), 1)} | "
                     f"{_fmt(100 * i['sign_flip_share'] if 'sign_flip_share' in i else None, 1)}% | "
                     f"{_fmt(r['leaf_deviations'].get('pearson_r'))} |")
        L += ["", "Conclusion level (main mixed model refitted on the subsample in each administration):"]
        for k, r in b.items():
            c = r.get("conclusion")
            if c:
                L.append(f"- {lab.get(k, k)}: coefficients r = {_fmt(c['pearson_r_coefficients'])}, sign agreement "
                         f"{_fmt(c['sign_agreement'], 2)}, significance agreement {_fmt(c['significance_agreement'], 2)}, "
                         f"largest change {_fmt(c['max_abs_delta'], 1)} points, all within the first CI: "
                         f"{'yes' if c['all_within_administration_1_ci'] else 'no'}.")
        L += ["", "Sub-domain tables: `tables/retest_by_family.csv`, `retest_by_cluster.csv`, `retest_by_emotion_cluster.csv`."]
    else:
        L.append("Not available (no retest outputs).")
    cr = res.get("b_components_retest") or {}
    if cr:
        L += ["", "V-A-C-U-S retest (two administrations): " + "; ".join(
            f"{lab.get(k, k)} ICC(2,1) {_fmt(v['overall'].get('icc21'))}" for k, v in cr.items()) + "."]
    c = res.get("c_agreement")
    L += ["", "## c. Agreement of the five models", ""]
    if c:
        nk = len(c["models"])
        L.append(f"{nk} models, {c['n_cells']:,} cells: ICC(2,1) {_fmt(c['icc21'])}, ICC(2,{nk}) "
                 f"{_fmt(c.get(f'icc2{nk}'))}; pairwise r {_fmt(c['pairwise_r_range'][0])} to {_fmt(c['pairwise_r_range'][1])}; "
                 f"on the leaf deviations alone ICC(2,1) {_fmt(c['icc21_leaf_deviations'])}.")
    else:
        L.append("Not available.")
    L += ["", "## d. Leaf to family", "", "| Target | r with Stage 22 family score (all cells) | median r per family | "
          "share of within-family variance between leaves | leaf x emotion share | its reliability |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for k, d in res["d_leaf_to_family"].items():
        L.append(f"| {lab.get(k, k)} | {_fmt(d.get('r_leaf_mean_vs_stage22_family_all_cells'))} | "
                 f"{_fmt(d.get('r_leaf_mean_vs_stage22_family_median_over_families'))} | {_fmt(d['share_between_leaves_within_family'])} | "
                 f"{_fmt(d['share_leaf_x_emotion'])} | {_fmt(d.get('leaf_x_emotion_reliability'))} |")
    L += ["", "The reliability is the share of the leaf x emotion mean square that exceeds the measurement-error variance "
          "per cell (from the retest subsample).", "", "## e. Components at leaf level", "",
          "Main mixed model: ECBSS on the five standardised components; random intercept for emotion crossed with nested "
          "random intercepts for family, cluster within family and leaf within cluster. Coefficients in ECBSS points per SD "
          "of the component, with the p values of the model, of the rank-based refit, of the partial Spearman correlation "
          "and of the emotion-level Freedman-Lane test.", "",
          "| Target | " + " | ".join(DIMS) + " | variance shares (emotion, family, cluster, leaf, residual) |",
          "| --- | " + " | ".join("---" for _ in DIMS) + " | --- |"]
    for k, mm in res.get("e_main_model", {}).items():
        cells = []
        for d in DIMS:
            t = mm["fixed"][d]
            pr = (mm.get("rank_based", {}).get("fixed", {}).get(d) or {}).get("p")
            ps = (mm.get("spearman_partial", {}).get(d) or {}).get("p")
            pf = (mm.get("permutation_freedman_lane", {}).get(d) or {}).get("p")
            cells.append(f"{t['estimate']:.1f} ({_fmt(t['p'])}; {_fmt(pr)}; {_fmt(ps)}; {_fmt(pf)})")
        vs = mm["variance_share"]
        L.append(f"| {lab.get(k, k)} | " + " | ".join(cells) + " | "
                 + ", ".join(_fmt(vs.get(x), 3) for x in ("emotion", "family", "cluster", "leaf", "residual")) + " |")
    L += ["", "Family-specific slopes (RQ4):", "",
          "| Target | R2 within, five | R2 within, valence | CV R2, five | CV R2, valence | CV R2, leaf slopes | "
          "permutation p: V, A, C, U, S | A+C+U+S beyond V |", "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for k, e in res["e_components"].items():
        pp = ", ".join(_fmt(e["permutation"][d]["p"]) for d in DIMS)
        L.append(f"| {lab.get(k, k)} | {_fmt(e['r2_within_five_components'])} | {_fmt(e['r2_within_valence_only'])} | "
                 f"{_fmt(e['cv_r2']['five_components'])} | {_fmt(e['cv_r2']['valence_only'])} | "
                 f"{_fmt(e['cv_r2']['five_components_leaf_slopes'])} | {pp} | {_fmt(e['permutation']['A+C+U+S beyond V']['p'])} |")
    e0 = res["e_components"].get(MEAN)
    if e0:
        signs = list(e0["valence_slope_sign_by_family"].values())
        L += ["", f"Valence slopes (five-model mean): positive in {signs.count(1)} families, negative in {signs.count(-1)}; "
              f"VIF {', '.join(f'{d} {v:.2f}' for d, v in e0['vif'].items())}; V-C correlation "
              f"{_fmt(e0['component_correlations']['V']['C'], 2)}."]
    L += ["", "## f. Near-duplicate pairs", "",
          "Flagged pairs (near-duplicate or nested in the review notes) against all other pairs from the same two families. "
          "Leaf-deviation r is the headline: raw profiles of same-family leaves share the family profile.", "",
          "| Target | pairs | leaf-deviation r (baseline) | percentile | mean abs. difference (baseline) | percentile | raw r percentile |",
          "| --- | ---: | --- | ---: | --- | ---: | ---: |"]
    for k, f in res["f_near_duplicates"].items():
        if not f.get("available", True):
            continue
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
    h = res.get("h_analytical") or {}
    L += ["", "## h. Analytical benchmark", ""]
    if h:
        L += ["E(e,l) = sum_d component(e,d) w~(l,d), with the L1-normalised leaf sensitivity weights, against the direct "
              "scores. Per taxonomy level: r of the two parts and the level's share of the cross-product (the shares sum to 1).", "",
              "| Target | r overall | Lin's CCC | emotion: r (share) | family: r (share) | cluster: r (share) | leaf: r (share) |",
              "| --- | ---: | ---: | --- | --- | --- | --- |"]
        for k, v in h.items():
            lv = v["levels"]
            L.append(f"| {lab.get(k, k.replace('_', ' '))} | {_fmt(v['r'])} | {_fmt(v['lin_ccc'])} | " + " | ".join(
                f"{_fmt(lv[x]['r'])} ({_fmt(lv[x]['share_of_cross_product'], 2)})" for x in ("emotion", "family", "cluster", "leaf")) + " |")
        L += ["", "Main effect and interaction with the emotion per level: `tables/analytical_convergence.csv`."]
        wa = res.get("h_weights_agreement")
        if wa:
            L.append("Agreement of the leaf weights across models, ICC(2,1): " + ", ".join(
                f"{d} {_fmt(v['icc21'])}" for d, v in wa["by_component"].items()) + ".")
    else:
        L.append("Not available (no leaf weights).")
    return "\n".join(L) + "\n"


def smoke_analysis(smoke_dir: Path = STAGE / "smoke", s22: Path = S22_OUT, out: Path = AN / "smoke") -> dict:
    """What the smoke-test cells allow: the readout model's emotions over every leaf (one pass), the
    coders' few batches, and, when the smoke test of the 15 Dec design ran, the retest and weight calls."""
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    files = {m["key"]: smoke_dir / f"cells_{m['key']}.csv" for m in _models() if (smoke_dir / f"cells_{m['key']}.csv").exists()}
    if not files:
        raise SystemExit(f"no smoke cells in {smoke_dir}")
    cells = {k: pd.read_csv(p) for k, p in files.items()}
    key = max(cells, key=lambda k: (cells[k]["emotion"].nunique(), len(cells[k])))   # the most complete smoke matrix
    lg = cells[key].assign(pass_id="a1")
    res: dict = {"source": str(smoke_dir), "model": key, "not_possible": {
        "b_retest": "one call per emotion and model in the smoke test", "c_agreement": "the models scored different emotions",
        "e_components": "needs many emotions", "g_context": "needs an independent pass for every batch-mate",
        "g_within_cell_agreement": "one sample per coder"}}
    meta = lg.drop_duplicates("leaf_id").set_index("leaf_id")[["family", "cluster"]]
    Y = lg.pivot_table(index="emotion", columns="leaf_id", values="ecbss")
    leaves = [x for x in meta.index if x in Y.columns]
    Y = Y[leaves]
    fams = list(dict.fromkeys(meta.loc[leaves, "family"]))
    s22d = load_stage22(s22, [key], list(Y.index), fams)
    res["a_matrix"] = list(Y.shape)
    Y.round(2).to_csv(out / f"matrix_{key}_smoke.csv")
    dres, dtab = section_d(Y, s22d.get(key, {}).get("family"), meta, None)
    res["d_leaf_to_family"] = dres
    dtab.to_csv(out / "leaf_to_family_by_family_smoke.csv", index=False)
    fres, ftab = section_f(Y, meta, pairs)
    res["f_near_duplicates"] = fres
    ftab.to_csv(out / "near_duplicate_pairs_smoke.csv", index=False)
    gres, gtab = section_g(lg)
    res["g_randomisation"] = gres
    gtab.to_csv(out / "randomisation_by_position_smoke.csv", index=False)
    if "ecbss_stated" in lg:
        res["readout"] = {"cells": int(len(lg)), "distinct_readout": int(lg["ecbss"].round(1).nunique()),
                          "distinct_stated": int(lg["ecbss_stated"].nunique()),
                          "r_readout_stated": float(stats.pearsonr(lg["ecbss"], lg["ecbss_stated"])[0])}
    others = {}
    for k, c in cells.items():
        if k == key:
            continue
        half = int(c["position"].max()) // 2
        others[k] = {"cells": int(len(c)), "calls": int(c["call_id"].nunique()),
                     "batch_sizes": sorted(int(x) for x in c["batch_size"].unique()),
                     "distinct_values": int(c["ecbss"].nunique()),
                     "share_multiple_of_50": float((c["ecbss"] % 50 == 0).mean()),
                     "mean_score_by_position_first_half_minus_second": float(
                         c[c["position"] <= half]["ecbss"].mean() - c[c["position"] > half]["ecbss"].mean())}
    res["other_models"] = others
    extra = {}
    for k in files:
        for name in ("retest_cells", "weights"):
            p = smoke_dir / f"{name}_{k}.csv"
            if p.exists():
                extra.setdefault(k, {})[name] = int(len(pd.read_csv(p)))
    if extra:
        res["retest_and_weights_rows"] = extra
    (out / "leaf_results_smoke.json").write_text(json.dumps(_clean(res), indent=2, default=_json))
    t = gres["score"]["terms"]
    na = fres.get("neg_mean_abs_diff", {}).get("flagged_overlap", {}) if fres.get("available", True) else {}
    md = ["# Stage 23 smoke-test analysis", "",
          f"{key}: {Y.shape[0]} emotions x {Y.shape[1]} leaves, one pass. Not possible on the smoke cells: "
          + "; ".join(f"{k} ({v})" for k, v in res["not_possible"].items()) + ".", "",
          f"- d: leaf mean per family against the Stage 22 family score ({Y.shape[0] * len(fams)} cells): r "
          f"{_fmt(dres.get('r_leaf_mean_vs_stage22_family_all_cells'))}; share of within-family variance between leaves "
          f"{_fmt(dres['share_between_leaves_within_family'])}.",
          f"- f: {na.get('n_pairs', 0)} flagged pairs; mean absolute difference over the emotions "
          f"{_fmt(-na['mean_value'] if na else None, 1)} against {_fmt(-na['mean_baseline'] if na else None, 1)} for other "
          f"pairs from the same families (mean percentile of similarity {_fmt(na.get('mean_percentile'), 2)}).",
          f"- g: position {t['position_c']['estimate']:.2f} points per step [{t['position_c']['ci95'][0]:.2f}, "
          f"{t['position_c']['ci95'][1]:.2f}]"
          + (f"; largest batch {t['largest_batch']['estimate']:.1f} [{t['largest_batch']['ci95'][0]:.1f}, "
             f"{t['largest_batch']['ci95'][1]:.1f}]" if "largest_batch" in t else "") + " (emotion, leaf and call random intercepts)."]
    if "readout" in res:
        md.append(f"- Readout: {res['readout']['distinct_readout']} distinct values against {res['readout']['distinct_stated']} "
                  f"stated; r {_fmt(res['readout']['r_readout_stated'])}.")
    md.append("- Other models: " + "; ".join(f"{k} {v['cells']} cells, {v['distinct_values']} distinct values"
                                             for k, v in others.items()) + ".")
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
        print(json.dumps({k: r[k] for k in ("model", "a_matrix") if k in r}, indent=1))
        return
    r = run_analysis(Path(a.stage23), Path(a.stage22), Path(a.out) if a.out else AN, a.n_perm)
    print((Path(a.out) if a.out else AN) / "results.md")
    print(results_md(r))


if __name__ == "__main__":
    main()
