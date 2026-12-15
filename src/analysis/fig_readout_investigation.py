"""Supplementary figure: why the probability-weighted readout (six panels).

A  value distribution of the stated integers and of the readout (same calls)
B  readout against the stated answer of the same call
C  rejected letter-coded answer scale: forward against reversed lettering
D  test-retest of the readout (two independent administrations)
E  sign changes between administrations by the readout's sign probability
F  sampling estimate (five calls, sign-conditioned mean) against the readout
No network calls. Data: the bias-family administrations of DeepSeek V4.1 Flash reported in the paper
(src/review_stages/22_full_rescore/outputs/v41flash/{a1,a2}/ecbss_readout_raw.csv and estimator_check.csv)
and the rejected letter-coded pilot (src/review_stages/19_reliability_test_retest/outputs/pilot_letter_format_rejected).
Usage: python3 src/analysis/fig_readout_investigation.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("viz2", ROOT / "src/analysis/visualizations_v2.py")
viz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(viz)  # applies the shared rcParams and provides _save

R19 = ROOT / "src/review_stages/19_reliability_test_retest/outputs"
R22 = ROOT / "src/review_stages/22_full_rescore/outputs/v41flash"
EST = R22 / "estimator_check.csv"
BLUE, RED, GREY, DARK = "#1a6fa3", "#c0392b", "#8c8c8c", "#333333"


def long(path: Path, value: str) -> pd.Series:
    df = pd.read_csv(path).set_index("emotion")
    s = df.stack()
    s.index.names = ["emotion", "family"]
    return s.rename(value)


def icc21(x: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([x, y]).astype(float)
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(axis=0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(axis=1, keepdims=True) - X.mean(axis=0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def label(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")


def main() -> None:
    raw1 = pd.read_csv(R22 / "a1/ecbss_readout_raw.csv").set_index(["emotion", "family_key"])
    raw2 = pd.read_csv(R22 / "a2/ecbss_readout_raw.csv").set_index(["emotion", "family_key"])
    raw2 = raw2.reindex(raw1.index)
    stated1, read1 = raw1["ecbss_stated"].to_numpy(float), raw1["ecbss"].to_numpy(float)
    stated2, read2 = raw2["ecbss_stated"].to_numpy(float), raw2["ecbss"].to_numpy(float)
    psign = raw1["p_sign"].to_numpy(float)
    fwd = long(R19 / "pilot_letter_format_rejected/ecbss_forward.csv", "fwd")
    rev = long(R19 / "pilot_letter_format_rejected/ecbss_reverse.csv", "rev")
    letters = pd.concat([fwd, rev], axis=1).dropna()
    est = pd.read_csv(EST)
    est = est[est["status"] == "ok"]
    # readout of the same cells in the first administration
    est_idx = pd.MultiIndex.from_frame(est[["emotion", "family_key"]])
    est_read = raw1["ecbss"].reindex(est_idx).to_numpy(float)
    est_samp = est["ecbss"].to_numpy(float)

    stats = {
        "n_cells": int(len(read1)),
        "distinct_stated": int(np.unique(stated1).size), "distinct_readout": int(np.unique(np.round(read1, 1)).size),
        "r_readout_vs_stated": float(np.corrcoef(read1, stated1)[0, 1]),
        "r_letters_forward_vs_reversed": float(np.corrcoef(letters["fwd"], letters["rev"])[0, 1]),
        "icc21_readout_retest": icc21(read1, read2), "icc21_stated_retest": icc21(stated1, stated2),
        "r_sampling_vs_readout": float(np.corrcoef(est_samp[np.isfinite(est_read)], est_read[np.isfinite(est_read)])[0, 1]),
        "n_estimator_cells": int(np.isfinite(est_read).sum()),
    }
    sign_changed = np.sign(read1) != np.sign(read2)
    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    lab = [".50-.60", ".60-.70", ".70-.80", ".80-.90", ".90-1"]
    b = pd.cut(psign, bins=bins, labels=lab, include_lowest=True)
    rate = pd.Series(sign_changed).groupby(b, observed=False).mean()
    cnt = pd.Series(sign_changed).groupby(b, observed=False).size()
    stats["sign_change_rate_by_psign"] = {k: (float(rate[k]), int(cnt[k])) for k in lab}
    sd_all = float(np.std(read1, ddof=1))
    sem = sd_all * np.sqrt(1 - stats["icc21_readout_retest"])
    stats["sdc95_readout"] = float(1.96 * np.sqrt(2) * sem)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    (aA, aB, aC), (aD, aE, aF) = axes
    # A distributions
    edges = np.linspace(-1000, 1000, 201)
    aA.hist(read1, bins=edges, color=BLUE, alpha=0.75, label=f"readout ({stats['distinct_readout']:,} values)")
    vals, counts = np.unique(stated1, return_counts=True)
    aA.vlines(vals, 0, counts / 10.0, color=RED, lw=1.1, label=f"stated ({stats['distinct_stated']} values; counts / 10)")
    aA.set_xlabel("Cell value (rubric points)"); aA.set_ylabel("Cells")
    aA.set_ylim(0, aA.get_ylim()[1] * 1.45)
    aA.legend(frameon=True, framealpha=0.95, edgecolor="none", loc="upper left", fontsize=6.3)
    aA.set_title("Resolution of the two readings", loc="left")
    # B readout vs stated
    jit = np.random.default_rng(1).normal(0, 6, len(stated1))
    aB.scatter(stated1 + jit, read1, s=2, color=BLUE, alpha=0.35, lw=0)
    aB.plot([-1000, 1000], [-1000, 1000], ls=":", color=DARK, lw=0.8)
    aB.set_xlabel("Stated answer"); aB.set_ylabel("Readout (same call)")
    aB.set_title(f"Same call: r = {stats['r_readout_vs_stated']:.2f}", loc="left")
    # C letters
    aC.scatter(letters["fwd"], letters["rev"], s=2, color=GREY, alpha=0.4, lw=0)
    aC.plot([-1000, 1000], [-1000, 1000], ls=":", color=DARK, lw=0.8)
    aC.set_xlabel("Forward lettering"); aC.set_ylabel("Reversed lettering")
    aC.set_title(f"Letter-coded scale (rejected): r = {stats['r_letters_forward_vs_reversed']:.2f}", loc="left", fontsize=8)
    # D retest
    aD.scatter(read1, read2, s=2, color=BLUE, alpha=0.35, lw=0)
    aD.plot([-1000, 1000], [-1000, 1000], ls=":", color=DARK, lw=0.8)
    for off in (-stats["sdc95_readout"], stats["sdc95_readout"]):
        aD.plot([-1000, 1000], [-1000 + off, 1000 + off], ls="--", color=GREY, lw=0.6)
    aD.set_xlabel("Administration 1"); aD.set_ylabel("Administration 2")
    aD.set_title(f"Retest: ICC = {stats['icc21_readout_retest']:.3f} (stated {stats['icc21_stated_retest']:.3f})", loc="left", fontsize=8)
    # E sign change by p_sign
    x = np.arange(len(lab))
    aE.bar(x, rate.reindex(lab).to_numpy() * 100, color=[RED if i < 2 else BLUE for i in range(len(lab))], width=0.7)
    for i, k in enumerate(lab):
        aE.text(i, rate[k] * 100 + 1, f"n={cnt[k]}", ha="center", fontsize=6)
    aE.set_xticks(x, lab, rotation=0, fontsize=6.5)
    aE.set_xlabel("Sign probability (administration 1)"); aE.set_ylabel("Sign changed on retest (%)")
    aE.set_title("Sign probability flags unstable cells", loc="left", fontsize=8)
    # F sampling vs readout
    ok = np.isfinite(est_read)
    low = est["p_sign"].to_numpy(float) < 0.8
    aF.scatter(est_read[ok & ~low], est_samp[ok & ~low], s=8, color=BLUE, alpha=0.7, lw=0, label="sign probability >= .80")
    aF.scatter(est_read[ok & low], est_samp[ok & low], s=8, color=RED, alpha=0.7, lw=0, label="sign probability < .80")
    aF.plot([-1000, 1000], [-1000, 1000], ls=":", color=DARK, lw=0.8)
    aF.set_xlabel("Readout"); aF.set_ylabel("Five-call sampling estimate")
    aF.set_title(f"Sampling estimate: r = {stats['r_sampling_vs_readout']:.2f} (n = {stats['n_estimator_cells']})", loc="left", fontsize=8)
    aF.legend(frameon=False, fontsize=6, loc="upper left")
    for ax, s in zip([aA, aB, aC, aD, aE, aF], "ABCDEF"):
        label(ax, s)
        if ax is not aE and ax is not aA:
            ax.set_xlim(-1000, 1000); ax.set_ylim(-1000, 1000)
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    viz._save(fig, "figS_readout_investigation")
    out = ROOT / "src/review_stages/analysis_outputs/readout_investigation.json"
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
