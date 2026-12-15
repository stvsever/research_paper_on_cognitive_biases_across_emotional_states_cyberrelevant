"""Batching check of the bias-level instrument (Stage 23).

Question: does a bias receive the same score when it is rated together with 18 other biases in one
call as when it is rated alone, and does its position within the batch matter? For a seeded random
sample of emotions and, per emotion, a seeded random set of 19 leaves, three conditions are scored:
  batch    the 19 leaves in one call, in a random order
  reorder  the same 19 leaves in one call, in a second random order
  single   every leaf alone, one call per leaf
  batch5   the same 19 leaves in four calls of at most five, in the order of `batch`
Models: DeepSeek V4.1 Flash (probability-weighted readout, temperature 0) and GLM-5.3 Flash (stated
value, temperature 0), with the Stage 23 instrument, prompts and endpoints (src/reliability/settings/leaf_rescore.yaml).
Both are deterministic, so differences between conditions are effects of the batch context.

Outputs: src/review_stages/23_leaf_rescore/batching_check/ (scores_long.csv, results.json,
fig_batching_check.png/.pdf, spend_ledger.jsonl).
Usage: python src/reliability/12_batching_check.py --emotions 20 --max-usd 1.0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "reliability"))
spec = importlib.util.spec_from_file_location("leaf", ROOT / "src/reliability/09_leaf_rescore.py")
leaf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leaf)
eng = leaf.eng
OUT = ROOT / "src/review_stages/23_leaf_rescore/batching_check"
MODELS = ("v41flash", "glm")
SEED = 20261215
TASK = "batching_check"


def design(n_emotions: int, inst) -> list[dict]:
    rng = np.random.default_rng(SEED)
    emos = list(rng.choice(leaf.emotions_list(), size=n_emotions, replace=False))
    rows = []
    for e in emos:
        lv = list(rng.choice(inst.ids, size=19, replace=False))
        o1, o2 = list(rng.permutation(lv)), list(rng.permutation(lv))
        rows.append({"emotion": e, "batch": o1, "reorder": o2})
    return rows


def run(n_emotions: int, max_usd: float, conds: tuple[str, ...]) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    eng.load_key_file(str(ROOT / ".env"))
    acct = eng._account()
    if acct is None:
        raise SystemExit("not started: the OpenRouter balance could not be read")
    eng.SPEND.load_ledger(OUT / "spend_ledger.jsonl")
    eng.SPEND.cap = eng.SPEND.prior + max_usd
    print(f"balance USD {acct['balance']:.2f}; earlier spend of this check USD {eng.SPEND.prior:.4f}; cap for this run USD {max_usd:.2f}")
    try:
        inst = leaf.Instrument(require_definitions=True)
    except SystemExit:
        inst = leaf.Instrument(require_definitions=False)
    des = design(n_emotions, inst)
    models = [m for m in leaf.CFG["models"] if m["key"] in MODELS]
    rows = []
    for m in models:
        tasks = []
        for d in des:
            e = d["emotion"]
            tasks.append(("batch", (e, 1, tuple(d["batch"]), f"{m['key']}/bc/{e}/batch")))
            tasks.append(("reorder", (e, 2, tuple(d["reorder"]), f"{m['key']}/bc/{e}/reorder")))
            tasks += [("single", (e, 3, (lv,), f"{m['key']}/bc/{e}/single/{lv}")) for lv in d["batch"]]
            tasks += [("batch5", (e, 4 + i, tuple(d["batch"][s:s + 5]), f"{m['key']}/bc/{e}/batch5/{i}"))
                      for i, s in enumerate(range(0, 19, 5))]
        tasks = [t for t in tasks if t[0] in conds]
        res = eng.par(tasks, lambda t, m=m: (t[0], leaf.score_batch(m, inst, t[1], task=TASK)), m["key"], workers=16)
        for cond, r in res:
            if r.get("status") != "ok":
                continue
            for pos, (lv, v) in enumerate(zip(r["leaves"], r["ecbss"]), 1):
                rows.append({"model": m["key"], "emotion": r["emotion"], "leaf_id": lv, "condition": cond,
                             "position": pos if cond != "single" else None, "ecbss": float(v)})
    long = pd.DataFrame(rows)
    old = OUT / "scores_long.csv"
    if old.exists():
        prev = pd.read_csv(old)
        long = pd.concat([prev[~prev["condition"].isin(conds)], long], ignore_index=True)
    long.to_csv(old, index=False)
    print(f"spent USD {eng.SPEND.total - eng.SPEND.prior:.4f} in this run")
    return long


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random, absolute agreement, single rater (McGraw and Wong ICC(A,1)) for two conditions."""
    d = np.c_[x, y]; n, k = d.shape
    gm = d.mean(); rm = d.mean(1); cm = d.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    sse = ((d - rm[:, None] - cm[None, :] + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def analyse(long: pd.DataFrame) -> dict:
    from scipy import stats
    out = {}
    for mk, g in long.groupby("model"):
        w = g.pivot_table(index=["emotion", "leaf_id"], columns="condition", values="ecbss").dropna()
        sd = w["batch"].std(ddof=1)
        res = {"cells": int(len(w)), "sd_batch": round(float(sd), 1)}
        pairs = [p for p in (("batch", "single"), ("batch", "reorder"), ("reorder", "single"), ("batch5", "single"), ("batch", "batch5"))
                 if p[0] in w and p[1] in w]
        for a, b in pairs:
            x, y = w[a].to_numpy(), w[b].to_numpy()
            dlt = y - x
            res[f"{a}_vs_{b}"] = {
                "r": round(float(np.corrcoef(x, y)[0, 1]), 3), "icc_a1": round(icc_a1(x, y), 3),
                "mean_diff": round(float(dlt.mean()), 1), "mean_abs_diff": round(float(np.abs(dlt).mean()), 1),
                "mean_abs_diff_sd": round(float(np.abs(dlt).mean() / sd), 3),
                "same_sign": round(float((np.sign(x) == np.sign(y)).mean()), 3),
                "wilcoxon_p": float(stats.wilcoxon(x, y).pvalue) if np.any(dlt != 0) else 1.0}
        bpos = g[g["condition"] == "batch"][["emotion", "leaf_id", "position"]]
        ww = w.reset_index().merge(bpos, on=["emotion", "leaf_id"])
        rho = stats.spearmanr(ww["position"], (ww["single"] - ww["batch"]).abs())
        res["position_vs_abs_diff_spearman"] = {"rho": round(float(rho.statistic), 3), "p": float(rho.pvalue)}
        out[mk] = res
    (OUT / "results.json").write_text(json.dumps(out, indent=2))
    return out


def figure(long: pd.DataFrame, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    labels = {"v41flash": "DeepSeek V4.1 Flash (readout)", "glm": "GLM-5.3 Flash (stated value)"}
    keys = [k for k in ("v41flash", "glm") if k in res]
    fig, axes = plt.subplots(len(keys), 3, figsize=(7.2, 2.6 * len(keys)), squeeze=False)
    for i, mk in enumerate(keys):
        w = long[long.model == mk].pivot_table(index=["emotion", "leaf_id"], columns="condition", values="ecbss").dropna()
        for j, (a, b, ttl) in enumerate((("batch", "single", "Batch of 19 vs one per call"),
                                         ("batch5", "single", "Batches of 5 vs one per call"),
                                         ("batch", "reorder", "Two orders of one batch"))):
            ax = axes[i, j]
            ax.axhline(0, color="#c8c8c8", lw=0.6); ax.axvline(0, color="#c8c8c8", lw=0.6)
            ax.plot([-1000, 1000], [-1000, 1000], color="#8c8c8c", lw=0.8, ls="--")
            ax.scatter(w[a], w[b], s=6, alpha=0.55, color=("#2f5d8a", "#5b8c5a", "#b5651d")[j], edgecolor="none")
            s = res[mk][f"{a}_vs_{b}"]
            ax.text(0.03, 0.97, f"r = {s['r']:.2f}\nICC(A,1) = {s['icc_a1']:.2f}\n|diff| = {s['mean_abs_diff_sd']:.2f} SD\nsame sign {100*s['same_sign']:.0f}%",
                    transform=ax.transAxes, va="top", fontsize=6.5)
            lim = max(200, float(np.nanmax(np.abs(w[[a, b]].to_numpy()))) * 1.08)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            nm = {"batch": "batch of 19", "batch5": "batch of 5", "single": "one per call", "reorder": "second order"}
            ax.set_xlabel(f"ECBSS, {nm[a]}", fontsize=7.5); ax.set_ylabel(f"ECBSS, {nm[b]}", fontsize=7.5)
            ax.tick_params(labelsize=6.5)
            ax.set_title(f"{labels[mk]}\n{ttl}", fontsize=7.5, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_batching_check.{ext}", dpi=300)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emotions", type=int, default=20)
    ap.add_argument("--max-usd", type=float, default=1.0)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--conditions", default="batch,reorder,single,batch5")
    a = ap.parse_args()
    long = pd.read_csv(OUT / "scores_long.csv") if a.analyse_only else run(a.emotions, a.max_usd, tuple(a.conditions.split(",")))
    res = analyse(long)
    figure(long, res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
