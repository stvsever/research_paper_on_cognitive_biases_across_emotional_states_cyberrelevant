"""Stage 18.7 - Effect-size harmonisation onto a common Cohen's d metric.

Every extracted statistic is converted to a standardised mean difference,
small-sample corrected to Hedges' g, given a sampling variance appropriate to
its design, and signed so that POSITIVE = the emotional state AMPLIFIES
bias-consistent responding relative to the comparison condition.

Coding rule: `es_value` is always recorded as an unsigned magnitude on its own
scale; the direction of the contrast is carried solely by `outcome_direction`.
This removes any ambiguity introduced by authors' arbitrary contrast coding.

Usage:  python3 src/meta_analysis/07_harmonize_effect_sizes.py
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

R_WITHIN = 0.5   # assumed test-retest correlation for within-subject contrasts
RHO_DEP = 0.6    # assumed correlation among dependent outcomes inside one study


def _groups(row) -> tuple[float, float]:
    n1, n2, nt = row["n1"], row["n2"], row["n_total"]
    if np.isfinite(n1) and np.isfinite(n2) and n1 > 1 and n2 > 1:
        return float(n1), float(n2)
    nt = float(nt) if np.isfinite(nt) else 40.0
    return nt / 2.0, nt / 2.0


def convert_row(row) -> dict:
    et, val, aux = row["es_type"], float(row["es_value"]), row["es_aux"]
    n1, n2 = _groups(row)
    n_tot = float(row["n_total"]) if np.isfinite(row["n_total"]) else n1 + n2
    design = row["design"]
    within = design in ("within",)
    corr = design == "correlational"
    val = abs(val)

    approx = ""
    if et == "d":
        d = val
    elif et == "g":
        d = val / lib.hedges_J(n1 + n2 - 2)
    elif et == "r":
        d = lib.r_to_d(val)
    elif et == "eta2p":
        d = lib.r_to_d(lib.eta2_to_r(val))
        approx = "eta2p->r->d"
    elif et == "f":
        d = lib.f_to_d(val, float(aux) if np.isfinite(aux) else n_tot - 2)
    elif et == "t_ind":
        d = lib.t_to_d_independent(val, n1, n2)
    elif et == "t_paired":
        d = lib.t_to_d_paired(val, n_tot, R_WITHIN)
        approx = "paired-t (r_ww=0.5)"
    elif et == "or":
        d = lib.or_to_d(val if val >= 1 else 1.0 / val)
        approx = "logit->d"
    elif et == "beta":
        d = lib.beta_to_d(val)
        approx = "standardised beta approximated as r"
    elif et == "smd_means":
        d = val
    else:
        raise ValueError(f"unhandled es_type {et}")

    d = abs(d) * float(row["outcome_direction"])

    if corr and et in ("r", "beta"):
        r = float(np.clip(abs(val), 0, 0.99))
        var = 4.0 / ((1.0 - r * r) * max(n_tot - 1.0, 1.0))
    elif within:
        var = lib.var_d_paired(d, n_tot, R_WITHIN)
    else:
        var = lib.var_d_independent(d, n1, n2)

    df = (n_tot - 1.0) if within else (n1 + n2 - 2.0)
    J = lib.hedges_J(df)
    g = J * d
    var_g = (J ** 2) * var
    return {
        "d": float(d),
        "g": float(g),
        "var_g": float(max(var_g, 1e-6)),
        "se_g": float(math.sqrt(max(var_g, 1e-6))),
        "n_analysis": float(n_tot),
        "n1_used": n1,
        "n2_used": n2,
        "conversion_note": approx,
    }


def aggregate_dependent(y: np.ndarray, v: np.ndarray, rho: float = RHO_DEP) -> tuple[float, float]:
    """Borenstein composite of correlated effects from one study."""
    m = len(y)
    if m == 1:
        return float(y[0]), float(v[0])
    mean = float(np.mean(y))
    s = float(np.sum(v))
    cross = 0.0
    for i in range(m):
        for j in range(m):
            if i != j:
                cross += rho * math.sqrt(v[i] * v[j])
    return mean, float((s + cross) / (m * m))


def main() -> None:
    df = pd.read_csv(lib.OUT / "06_extractions_validated.csv")
    conv = pd.DataFrame([convert_row(r) for _, r in df.iterrows()])
    out = pd.concat([df.reset_index(drop=True), conv], axis=1)

    # Winsorise implausible magnitudes (|g| > 3) to limit leverage of coding slips.
    n_winsor = int((out["g"].abs() > 3.0).sum())
    out["g_winsorised"] = out["g"].clip(-3.0, 3.0)

    out.to_csv(lib.OUT / "07_effects_harmonised.csv", index=False)

    # Study-level aggregation of dependent effects for the primary pooled models.
    agg_rows = []
    for (study, fam, blk), grp in out.groupby(["study_key", "bias_family", "emotion_block"]):
        gmean, gvar = aggregate_dependent(grp["g_winsorised"].values, grp["var_g"].values)
        head = grp.iloc[0]
        agg_rows.append({
            "study_key": study,
            "record_id": head["record_id"],
            "first_author": head["first_author"],
            "year": head["year"],
            "bias_family": fam,
            "family_label": head["family_label"],
            "emotion_block": blk,
            "modal_cluster": head["modal_cluster"],
            **{f"{d}_block": head[f"{d}_block"] for d in lib.DIMS},
            "design": head["design"],
            "induction": head["induction"],
            "quality": head["quality"],
            "cyber_context": head["cyber_context"],
            "n_effects": int(len(grp)),
            "n_analysis": float(grp["n_analysis"].max()),
            "g": float(gmean),
            "var_g": float(gvar),
            "se_g": float(math.sqrt(gvar)),
        })
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(lib.OUT / "07_effects_aggregated.csv", index=False)

    summary = {
        "n_effects_raw": int(len(out)),
        "n_effects_aggregated": int(len(agg)),
        "n_studies": int(out["study_key"].nunique()),
        "n_winsorised": n_winsor,
        "assumed_within_r": R_WITHIN,
        "assumed_dependency_rho": RHO_DEP,
        "g_describe": {k: float(v) for k, v in out["g_winsorised"].describe().items()},
        "pct_amplifying": float((out["g_winsorised"] > 0).mean() * 100),
        "median_abs_g": float(out["g_winsorised"].abs().median()),
        "conversion_types": out["es_type"].value_counts().to_dict(),
        "n_approximate_conversions": int((out["conversion_note"] != "").sum()),
        "median_n_per_effect": float(out["n_analysis"].median()),
    }
    lib.save_json(summary, "07_harmonisation_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
