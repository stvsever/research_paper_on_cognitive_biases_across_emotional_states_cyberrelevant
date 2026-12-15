"""Stage 18.6 - Validation and construct mapping of the curated extraction table.

Stage 18.5 produces evidence packets; those packets are read record by record and
each usable emotion-vs-comparison contrast on a cognitive-bias outcome is coded
by hand into `data/extractions_curated.tsv`. This stage enforces the coding
schema, resolves every coded emotion construct onto the frozen 239-term lexicon
(inheriting its V-A-C-U-S coordinates and k-means cluster) and every coded bias
construct onto one of the 11 taxonomy families, and reports what could not be
mapped.

Coding schema (tab-separated, one row per independent contrast)
--------------------------------------------------------------
record_id  doi  first_author  year  n_total  n1  n2  design  induction
emotion_block  emotion_construct  comparison  bias_family  bias_construct
bias_pole  outcome_direction  es_type  es_value  es_aux  sign_note
cyber_context  quality

design            : between | within | correlational | quasi
induction         : film|imagery|recall|music|vignette|task|stress_protocol|
                    social|feedback|natural|measured|scenario|mixed
bias_pole         : the direction on the outcome measure that counts as
                    bias-consistent responding (the pole that +1 refers to);
                    shared by the coder and the forecaster so that both use
                    one sign convention
outcome_direction : +1 if the emotion condition shifted responding toward
                    `bias_pole` relative to `comparison`, -1 if away from it
es_type           : d | g | r | eta2p | f | t_ind | t_paired | or | beta | smd_means
es_value          : the reported statistic on its own scale
es_aux            : degrees of freedom / second statistic where the conversion
                    needs it (e.g. df2 for F), or blank
quality           : high | moderate | low  (directness of the bias measure)
bias_family       : the family by mechanism, as coded in round 1; the round-2
                    ingest requires it. This validator accepts a blank value (a
                    row awaiting family coding) but a non-blank value must be a
                    known family. The mapping onto taxonomy leaves is a later,
                    blinded step.

Round-2 columns (written by _ingest_agent_extractions.py, passed through here):
contrast_id, statistic_verbatim, m1, sd1, m2, sd2, bias_construct_definition,
emotion_operationalisation, source_location, fulltext_verified, extraction_batch,
ingest_flags. The coding rules are in EXTRACTION_PROTOCOL.md.

Usage:  python3 src/meta_analysis/06_validate_extractions.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

sys.path.insert(0, str(lib.ROOT / "src"))
from analysis.data_loader import get_family_short_labels  # noqa: E402

REQUIRED = [
    "record_id", "doi", "first_author", "year", "n_total", "n1", "n2", "design", "induction",
    "emotion_block", "emotion_construct", "comparison", "bias_family", "bias_construct",
    "bias_pole", "outcome_direction", "es_type", "es_value", "es_aux", "sign_note", "cyber_context", "quality",
]
ES_TYPES = {"d", "g", "r", "eta2p", "f", "t_ind", "t_paired", "or", "beta", "smd_means"}
DESIGNS = {"between", "within", "correlational", "quasi"}


def validate_table(df: pd.DataFrame, blocks, fams) -> list[dict]:
    """The coding rules every row must satisfy (numeric columns already coerced).
    Shared with _ingest_agent_extractions.py."""
    problems: list[dict] = []
    for i, r in df.iterrows():
        if r["es_type"] not in ES_TYPES:
            problems.append({"row": int(i), "issue": f"bad es_type {r['es_type']}"})
        if r["design"] not in DESIGNS:
            problems.append({"row": int(i), "issue": f"bad design {r['design']}"})
        if r["emotion_block"] not in blocks:
            problems.append({"row": int(i), "issue": f"unknown emotion_block {r['emotion_block']}"})
        if str(r["bias_family"]).strip() and r["bias_family"] not in fams:
            problems.append({"row": int(i), "issue": f"unknown bias_family {r['bias_family']}"})
        if r["outcome_direction"] not in (-1, 1):
            problems.append({"row": int(i), "issue": f"bad outcome_direction {r['outcome_direction']}"})
        if not np.isfinite(r["es_value"]):
            problems.append({"row": int(i), "issue": "missing es_value"})
        if not str(r["bias_pole"]).strip():
            problems.append({"row": int(i), "issue": "missing bias_pole"})
        if r["es_type"] == "f" and not np.isfinite(r["es_aux"]):
            problems.append({"row": int(i), "issue": "F reported without df2 in es_aux"})
    return problems


def main() -> None:
    src = lib.DATA_DIR / "extractions_curated.tsv"
    df = pd.read_csv(src, sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Extraction table is missing columns: {missing}")

    for c in ["year", "n_total", "n1", "n2", "es_value", "es_aux", "outcome_direction"]:
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")

    blocks = lib.load_emotion_lexicon_blocks()
    fams = list(get_family_short_labels().keys())
    problems = validate_table(df, blocks, fams)

    if problems:
        lib.save_json(problems, "06_extraction_problems.json")
        raise SystemExit(f"{len(problems)} coding problems; see 06_extraction_problems.json")

    # Resolve emotion blocks onto the frozen lexicon and its affective geometry.
    emo = pd.read_csv(
        lib.ROOT / "src/review_stages/12_emotion_dimension_calibration/outputs/emotion_semantic_scores_wide.csv"
    )
    emo = emo[emo["status"] == "ok"].set_index("emotion")
    dimcols = {d: f"{d}_signed_score_m1000_to_p1000" for d in lib.DIMS}
    clusters = pd.read_csv(
        lib.ROOT / "src/review_stages/analysis_outputs/emotion_cluster_labels.csv", index_col=0
    ).iloc[:, 0]

    rows = []
    for blk, spec in blocks.items():
        members = [m for m in spec["canonical"] if m in emo.index]
        if not members:
            continue
        prof = {d: float(emo.loc[members, dimcols[d]].mean()) for d in lib.DIMS}
        cl = clusters.reindex(members).dropna().astype(int)
        modal = int(cl.mode().iloc[0]) if len(cl) else -1
        rows.append({
            "emotion_block": blk,
            "n_canonical": len(members),
            "modal_cluster": modal,
            "cluster_purity": float((cl == modal).mean()) if len(cl) else np.nan,
            **{f"{d}_block": prof[d] for d in lib.DIMS},
            "canonical_members": "|".join(members),
        })
    block_map = pd.DataFrame(rows).set_index("emotion_block")
    block_map.to_csv(lib.OUT / "06_emotion_block_map.csv")

    merged = df.join(block_map, on="emotion_block")
    merged["family_label"] = merged["bias_family"].map(get_family_short_labels())
    merged["study_key"] = merged["doi"].where(merged["doi"] != "", merged["record_id"])
    merged.to_csv(lib.OUT / "06_extractions_validated.csv", index=False)

    # Full-record assessment is auditable, not residual: every packet opened during
    # extraction ends up either in the curated table or in the rejection log with a
    # stated reason, so the eligibility step of the PRISMA flow reports counts that
    # can be checked line by line rather than a difference between two other numbers.
    rejected_path = lib.DATA_DIR / "extraction_rejected.txt"
    rejected = set()
    if rejected_path.exists():
        rejected = {ln.split("#")[0].strip() for ln in rejected_path.read_text().splitlines()
                    if ln.strip() and not ln.startswith("#")}
    n_included_records = int(merged["record_id"].nunique())

    summary = {
        "n_records_assessed_full": n_included_records + len(rejected),
        "n_records_excluded_full": len(rejected),
        "n_effects": int(len(merged)),
        "n_studies": int(merged["study_key"].nunique()),
        "n_records": int(merged["record_id"].nunique()),
        "total_participants": int(merged.groupby("study_key")["n_total"].max().sum()),
        "year_range": [int(merged["year"].min()), int(merged["year"].max())],
        "by_family": merged["family_label"].value_counts().to_dict(),
        "by_emotion_block": merged["emotion_block"].value_counts().to_dict(),
        "by_design": merged["design"].value_counts().to_dict(),
        "by_es_type": merged["es_type"].value_counts().to_dict(),
        "by_quality": merged["quality"].value_counts().to_dict(),
        "n_cyber_context": int((merged["cyber_context"].astype(str).str.lower() == "yes").sum()),
        "families_covered": int(merged["bias_family"].nunique()),
        "emotion_blocks_covered": int(merged["emotion_block"].nunique()),
        "modal_clusters_covered": sorted(set(merged["modal_cluster"].dropna().astype(int))),
    }
    lib.save_json(summary, "06_extraction_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
