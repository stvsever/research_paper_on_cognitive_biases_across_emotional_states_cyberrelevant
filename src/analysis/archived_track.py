"""Split the matrix-cell ("forcibly operationalised") comparison out of the
Stage 10 calibration results.

Since 12 Dec 2026 this comparison is not part of the paper, the figures or the
results summary. Stage 10 still computes it, so the analysis stays
reproducible; this module removes it from every reported output and writes it
to archive/forcibly_operationalised_track/ instead.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "archive/forcibly_operationalised_track"

# Top-level Stage 10 keys that belong entirely to the matrix-cell comparison.
_ARCHIVED_KEYS = ("resolution_matching", "block", "cluster", "family", "effect_forced",
                  "track_comparison", "primary_level_selection", "calibration_applied",
                  "validity_by_resolution")
# Keys inside aggregate_agreement that compare the matrix itself with the benchmark.
_ARCHIVED_AGGREGATE = ("pct_amplifying_llm", "pct_amplifying_absolute_difference",
                       "calibrated_matrix_mean_g", "family_rank_spearman", "family_rank_p",
                       "families_with_sign_disagreement")


def split_calibration(cal: dict) -> tuple[dict, dict]:
    """Return (reported, archived) parts of a Stage 10 results dict."""
    rep, arc = copy.deepcopy(cal), {}
    for k in _ARCHIVED_KEYS:
        if k in rep:
            arc[k] = rep.pop(k)
    agg = rep.get("aggregate_agreement", {})
    arc["aggregate_agreement"] = {k: agg.pop(k) for k in _ARCHIVED_AGGREGATE if k in agg}
    vd = rep.get("variance_decomposition", {})
    if "forcibly_operationalised" in vd:
        arc["variance_decomposition"] = {"forcibly_operationalised": vd.pop("forcibly_operationalised")}
    arc["subsets"] = {}
    for name, s in rep.get("subsets", {}).items():
        forced = {k: s.pop(k) for k in list(s) if k.startswith("forced_")}
        if forced:
            arc["subsets"][name] = forced
    return rep, arc


def write_archive(cal: dict) -> Path:
    _, arc = split_calibration(cal)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    out = ARCHIVE / "forced_track_results.json"
    out.write_text(json.dumps(arc, indent=2, default=float))
    return out
