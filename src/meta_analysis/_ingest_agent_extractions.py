"""Ingest the extraction agents' outputs into the curated extraction table.

Not part of the sequential pipeline: this is the writer of the round-2 extraction
step between Stage 18.5 and Stage 18.6. The agents follow EXTRACTION_PROTOCOL.md
and write, per batch,

  outputs/extraction_agent_out/batch_XXX.tsv              contrast rows (protocol section 8)
  outputs/extraction_agent_out/batch_XXX_decisions.jsonl  one decision per record

This script validates every row with the Stage 18.6 coding rules plus the round-2
rules (bias family by mechanism, given as one of the eleven family keys or their
three-letter codes; verbatim spans, source location, verification in the full-text
passages of the packet, a 1-df test for F, plausible ranges), converts the statistics the agents copy but do not compute
(`means` to a standardised mean difference, `chi2` and `z` to r), fills
bibliographic fields from the batch files, removes duplicate contrasts (same
record and contrast id, or the same statistic coded twice), and writes

  data/extractions_curated.tsv     one row per independent contrast
  data/extraction_rejected.txt     every record read in full and not coded, with its reason
  outputs/extraction_ingest_summary.json and extraction_ingest_problems.json

Records without a decision line are reported as pending and written to neither
file. A record the agent included but none of whose rows passes validation is
rejected with the validation problems as its reason.

Usage:
  python3 src/meta_analysis/_ingest_agent_extractions.py
  python3 src/meta_analysis/_ingest_agent_extractions.py --agent-dir DIR --out-dir DIR   (testing)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ma_lib", _HERE / "_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)
_spec6 = importlib.util.spec_from_file_location("ma_validate", _HERE / "06_validate_extractions.py")
v6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(v6)

CODABILITY_THRESHOLD = 11.0   # packet codability score (05_build_evidence_packets.py) at or above which a record is read

AGENT_COLS = ("record_id contrast_id doi first_author year n_total n1 n2 design induction emotion_block "
              "emotion_construct comparison bias_family bias_construct bias_pole outcome_direction es_type "
              "es_value es_aux m1 sd1 m2 sd2 statistic_verbatim sign_note cyber_context quality "
              "bias_construct_definition emotion_operationalisation source_location fulltext_verified").split()
ROUND2_COLS = ["contrast_id", "statistic_verbatim", "m1", "sd1", "m2", "sd2", "bias_construct_definition",
               "emotion_operationalisation", "source_location", "fulltext_verified", "extraction_batch",
               "ingest_flags"]
OUT_COLS = v6.REQUIRED + ROUND2_COLS

AGENT_ES_TYPES = {"d", "g", "t_ind", "t_paired", "f", "eta2p", "means", "r", "beta", "or", "chi2", "z"}
INDUCTIONS = {"film", "imagery", "recall", "music", "vignette", "task", "stress_protocol", "social", "feedback",
              "natural", "measured", "scenario", "mixed"}
QUALITY = {"high", "moderate", "low"}
FAMILY_CODES = {
    "att": "attention_salience_and_signal_detection_biases",
    "tru": "trust_source_credibility_and_truth_judgment_biases",
    "evi": "evidence_search_hypothesis_testing_and_belief_updating_biases",
    "mem": "memory_familiarity_and_source_monitoring_biases",
    "ris": "risk_probability_uncertainty_and_outcome_valuation_biases",
    "tem": "temporal_choice_default_action_and_commitment_biases",
    "soc": "social_influence_authority_affiliation_and_identity_biases",
    "slf": "self_assessment_attribution_and_metacognitive_biases",
    "int": "interface_choice_architecture_automation_and_warning_response_biases",
    "pri": "privacy_disclosure_and_self_presentation_biases",
    "aff": "affective_evaluation_and_mood_congruent_judgment_biases",
}
SPAN_MAX = 400  # protocol asks for at most 300 characters; allow some slack before rejecting

REJECTED_HEADER = ("# Record ids read in full during extraction that carried no codable contrast.\n"
                   "# One id per line; text after '#' is the reason.\n")

_NUM = re.compile(r"[-+−]?\d*\.?\d+")


def _num(x) -> float:
    try:
        return float(str(x).replace("−", "-").strip())
    except (TypeError, ValueError):
        return float("nan")


def _clean(x) -> str:
    return re.sub(r"\s+", " ", str(x if x is not None else "")).strip()


def read_agent_tsv(path: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Read an agent TSV tolerantly: header names are matched case-insensitively,
    surplus columns are reported, missing columns are added empty."""
    problems: list[dict] = []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return pd.DataFrame(columns=AGENT_COLS), problems
    header = [h.strip().lower() for h in rows[0]]
    unknown = [h for h in header if h not in AGENT_COLS]
    if unknown:
        problems.append({"file": path.name, "issue": f"unknown columns ignored: {unknown}"})
    recs = []
    for k, r in enumerate(rows[1:], 2):
        if len(r) != len(header):
            problems.append({"file": path.name, "line": k,
                             "issue": f"{len(r)} fields, header has {len(header)}; row skipped"})
            continue
        recs.append({h: _clean(v) for h, v in zip(header, r) if h in AGENT_COLS})
    df = pd.DataFrame(recs)
    for c in AGENT_COLS:
        if c not in df:
            df[c] = ""
    return df[list(AGENT_COLS)].fillna(""), problems


def read_decisions(path: Path) -> tuple[dict[str, dict], list[dict]]:
    out, problems = {}, []
    if not path.exists():
        return out, [{"file": path.name, "issue": "decisions file missing"}]
    for k, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except ValueError:
            problems.append({"file": path.name, "line": k, "issue": "not valid JSON"})
            continue
        rid = str(d.get("record_id", "")).strip()
        dec = str(d.get("decision", "")).strip().lower()
        if not rid or dec not in ("included", "excluded"):
            problems.append({"file": path.name, "line": k, "issue": f"bad decision line: {ln[:160]}"})
            continue
        if rid in out:
            problems.append({"file": path.name, "line": k, "issue": f"second decision for {rid}; first kept"})
            continue
        out[rid] = {"decision": dec, "reason": _clean(d.get("reason", "")), "n_rows": d.get("n_rows")}
    return out, problems


def row_issues(r: dict, batch_ids: set[str]) -> tuple[list[str], list[str]]:
    """(blocking issues, non-blocking flags) for one agent row, before conversion."""
    bad, flags = [], []
    if r["record_id"] not in batch_ids:
        bad.append("record_id not in this batch")
    if not r["contrast_id"]:
        bad.append("missing contrast_id")
    if r["es_type"] not in AGENT_ES_TYPES:
        bad.append(f"bad es_type {r['es_type']!r}")
    if r["induction"] not in INDUCTIONS:
        bad.append(f"bad induction {r['induction']!r}")
    if r["quality"] not in QUALITY:
        bad.append(f"bad quality {r['quality']!r}")
    if r["cyber_context"] not in ("yes", "no"):
        bad.append(f"bad cyber_context {r['cyber_context']!r}")
    fam = FAMILY_CODES.get(r["bias_family"].lower(), r["bias_family"])
    if fam not in FAMILY_CODES.values():
        bad.append(f"bias_family must be one of the eleven families (code or key), got {r['bias_family']!r}")
    else:
        r["bias_family"] = fam
    if r["fulltext_verified"].lower() != "true":
        bad.append("statistic not verified in the full text (fulltext_verified is not true)")
    for f in ("statistic_verbatim", "source_location", "bias_construct_definition", "emotion_operationalisation",
              "bias_pole", "bias_construct", "emotion_construct", "comparison"):
        if not r[f]:
            bad.append(f"missing {f}")
    for f in ("bias_construct_definition", "emotion_operationalisation"):
        if len(r[f]) > SPAN_MAX:
            flags.append(f"{f} longer than {SPAN_MAX} characters")
    n_total = _num(r["n_total"])
    if not (np.isfinite(n_total) and n_total >= 2):
        bad.append("missing or implausible n_total")
    n1, n2 = _num(r["n1"]), _num(r["n2"])
    if np.isfinite(n1) and np.isfinite(n2) and np.isfinite(n_total) and n1 + n2 > n_total * 1.05 + 1:
        flags.append("n1 + n2 exceeds n_total")
    et = r["es_type"]
    val = _num(r["es_value"])
    if et == "means":
        ms = [_num(r[c]) for c in ("m1", "sd1", "m2", "sd2")]
        if not all(np.isfinite(x) for x in ms) or ms[1] <= 0 or ms[3] <= 0:
            bad.append("es_type means needs m1, sd1, m2, sd2 (SDs > 0)")
    elif not np.isfinite(val):
        bad.append("es_value not numeric")
    else:
        a = abs(val)
        if et in ("r", "beta") and a >= 1:
            bad.append(f"{et} outside (-1, 1)")
        if et == "eta2p" and not (0 <= val < 1):
            bad.append("eta2p outside [0, 1)")
        if et == "or" and val <= 0:
            bad.append("odds ratio must be positive")
        if et in ("d", "g") and a > 5:
            flags.append(f"|{et}| > 5")
        if val < 0:
            flags.append("negative es_value made absolute")
    sv = r["statistic_verbatim"]
    if et == "f":
        m = re.search(r"F\s*\(\s*(\d+(?:\.\d+)?)\s*[,;]\s*(\d+(?:\.\d+)?)\s*\)", sv)
        if m and float(m.group(1)) != 1.0:
            bad.append(f"F with {m.group(1)} numerator df is an omnibus test, not the focal contrast")
        if m and not np.isfinite(_num(r["es_aux"])):
            r["es_aux"] = m.group(2)
            flags.append("es_aux (df2) taken from statistic_verbatim")
        if not np.isfinite(_num(r["es_aux"])):
            bad.append("F without df2 in es_aux")
    if et in ("chi2", "z") and not (np.isfinite(_num(r["es_aux"])) or np.isfinite(n_total)):
        bad.append(f"{et} needs N in es_aux or n_total")
    if et not in ("means",) and np.isfinite(val) and sv:
        nums = [abs(_num(x)) for x in _NUM.findall(sv.replace("−", "-"))]
        if nums and not any(abs(abs(val) - x) <= 0.0051 for x in nums if np.isfinite(x)):
            flags.append("es_value not found in statistic_verbatim")
    od = r["outcome_direction"].replace("+", "")
    if od not in ("1", "-1"):
        bad.append(f"bad outcome_direction {r['outcome_direction']!r}")
    return bad, flags


def convert(r: dict, flags: list[str]) -> dict:
    """Agent statistic types the pipeline does not take directly become pipeline types."""
    et = r["es_type"]
    n_total = _num(r["n_total"])
    if et == "means":
        n1, n2 = _num(r["n1"]), _num(r["n2"])
        if not (np.isfinite(n1) and np.isfinite(n2)):
            n1 = n2 = n_total / 2.0
            flags.append("group sizes assumed equal for the means conversion")
        d = lib.smd_from_means(_num(r["m1"]), _num(r["m2"]), _num(r["sd1"]), _num(r["sd2"]), n1, n2)
        r["es_type"], r["es_value"], r["es_aux"] = "smd_means", f"{abs(d):.4f}", ""
        flags.append("d computed from means and SDs at ingest")
    elif et in ("chi2", "z"):
        n = _num(r["es_aux"]) if np.isfinite(_num(r["es_aux"])) else n_total
        v = abs(_num(r["es_value"]))
        rr = math.sqrt(v / n) if et == "chi2" else v / math.sqrt(n)
        r["es_type"], r["es_value"], r["es_aux"] = "r", f"{min(rr, 0.999):.4f}", ""
        flags.append(f"r computed from {et} and N = {n:g} at ingest")
    else:
        r["es_value"] = str(abs(_num(r["es_value"])))
    r["outcome_direction"] = "1" if r["outcome_direction"].replace("+", "") == "1" else "-1"
    return r



def base_reason_code(text: str) -> str:
    """Reason code of the extraction protocol for a free-text rejection reason of the base table."""
    t = text.lower()
    rules = [("duplicate", "duplicate_report"), ("manipulation check", "manipulation_check_only"),
             ("checks only", "manipulation_check_only"), ("stimul", "stimulus_not_state"),
             ("stereotype valence", "stimulus_not_state"), ("sender emotional", "stimulus_not_state"),
             ("diagnos", "diagnosis_not_state"), ("clinical", "diagnosis_not_state"), ("trait", "trait_not_state"),
             ("the outcome", "affect_is_outcome"), ("affect is", "affect_is_outcome"),
             ("third part", "other_person_state"), ("another person", "other_person_state"),
             ("statistic", "no_convertible_statistic"), ("sample size", "no_convertible_statistic"),
             ("interaction", "no_convertible_statistic"), ("not located", "no_convertible_statistic"),
             ("not an affective state", "non_affective_predictor"), ("not mood", "non_affective_predictor"),
             ("predictor is", "non_affective_predictor"), ("no affective", "non_affective_predictor"),
             ("manipulated", "non_affective_predictor"), ("no bias outcome", "no_bias_outcome"),
             ("response", "no_bias_outcome"), ("not a bias", "no_bias_outcome"), ("review", "not_primary"),
             ("meta-analysis", "not_primary")]
    for key, code in rules:
        if key in t:
            return code
    return "other"

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-dir", default=str(lib.OUT / "extraction_agent_out"))
    ap.add_argument("--batch-dir", default=str(lib.OUT / "extraction_batches"))
    ap.add_argument("--out-dir", default=str(lib.DATA_DIR))
    ap.add_argument("--report-dir", default=str(lib.OUT))
    ap.add_argument("--base-table", default=str(lib.OUT / "extraction_batches" / "round1_extractions_curated.tsv"),
                    help="contrasts coded before the agent extraction; their reports are not re-coded")
    ap.add_argument("--base-rejected", default=str(lib.OUT / "extraction_batches" / "round1_extraction_rejected.txt"))
    ap.add_argument("--no-base", action="store_true", help="agent extraction only (diagnostic)")
    ap.add_argument("--min-codability", type=float, default=CODABILITY_THRESHOLD,
                    help="records below this packet codability score are not used (default %(default)s)")
    args = ap.parse_args()
    agent_dir, batch_dir = Path(args.agent_dir), Path(args.batch_dir)
    out_dir, report_dir = Path(args.out_dir), Path(args.report_dir)

    blocks = lib.load_emotion_lexicon_blocks()
    fams = list(v6.get_family_short_labels().keys())
    batch_meta: dict[str, dict] = {}
    batch_members: dict[str, set[str]] = {}
    for bf in sorted(batch_dir.glob("batch_*.jsonl")):
        ids = set()
        for ln in bf.read_text().splitlines():
            if ln.strip():
                rec = json.loads(ln)
                batch_meta[rec["record_id"]] = rec
                ids.add(rec["record_id"])
        batch_members[bf.stem] = ids
    # Codability threshold: only records whose evidence packet scores at or above it are used.
    cod = pd.read_csv(batch_dir / "records.csv", usecols=["record_id", "codability"]).set_index("record_id")["codability"]
    eligible = set(cod[cod >= args.min_codability].index)
    n_all_members = sum(len(ids) for ids in batch_members.values())
    batch_members = {b: ids & eligible for b, ids in batch_members.items()}
    below_read: set[str] = set()
    # Reports already coded (or read in full and rejected) before the agent extraction keep that
    # coding: their agent decisions and rows are not used, and their contrasts enter unchanged.
    base = pd.DataFrame(columns=OUT_COLS)
    base_rejected: dict[str, str] = {}
    if not args.no_base and Path(args.base_table).exists():
        base = pd.read_csv(args.base_table, sep="\t", dtype=str, keep_default_na=False)
        for ln in Path(args.base_rejected).read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                rid, _, why = ln.partition("#")
                base_rejected[rid.strip()] = f"{base_reason_code(why)}: {why.strip()}"
    base_ids = set(base["record_id"]) | set(base_rejected)
    n_agent_skipped_base: set[str] = set()

    problems: list[dict] = []
    kept: list[dict] = []
    decisions: dict[str, dict] = {}
    row_fail: dict[str, list[str]] = {}
    tsvs = sorted(agent_dir.glob("batch_*.tsv"))
    n_rows_read = 0
    for tsv in tsvs:
        batch = tsv.stem
        dec, dp = read_decisions(agent_dir / f"{batch}_decisions.jsonl")
        problems += dp
        for rid, d in dec.items():
            if rid in base_ids:
                n_agent_skipped_base.add(rid)
                continue
            if rid not in eligible:
                below_read.add(rid)
                continue
            if rid in decisions:
                problems.append({"batch": batch, "record_id": rid, "issue": "decision also given in another batch; first kept"})
                continue
            decisions[rid] = {**d, "batch": batch}
        df, tp = read_agent_tsv(tsv)
        problems += tp
        members = batch_members.get(batch, set(dec))
        n_rows_read += len(df)
        for _, row in df.iterrows():
            r = {c: _clean(row[c]) for c in AGENT_COLS}
            if r["record_id"] in base_ids or r["record_id"] not in eligible:
                continue
            bad, flags = row_issues(r, members)
            d = decisions.get(r["record_id"], {})
            if d.get("decision") == "excluded":
                bad.append("record excluded in the decisions file")
            if bad:
                problems.append({"batch": batch, "record_id": r["record_id"], "contrast_id": r["contrast_id"],
                                 "issue": "; ".join(bad)})
                row_fail.setdefault(r["record_id"], []).extend(bad)
                continue
            r = convert(r, flags)
            meta = batch_meta.get(r["record_id"], {})
            if not r["doi"]:
                r["doi"] = meta.get("doi", "")
            if not r["first_author"]:
                r["first_author"] = meta.get("first_author", "")
            if not r["year"]:
                r["year"] = str(meta.get("year") or "")
            r["extraction_batch"] = batch
            r["ingest_flags"] = "; ".join(flags)
            r["fulltext_verified"] = "true"
            kept.append(r)
    for rid in sorted(set(decisions) - set().union(*batch_members.values()) if batch_members else set()):
        problems.append({"record_id": rid, "issue": "decision for a record that is in no batch file"})

    cur = pd.DataFrame(kept, columns=list(AGENT_COLS) + ["extraction_batch", "ingest_flags"])
    n_before = len(cur)
    cur["_ckey"] = cur["contrast_id"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)
    dup1 = cur.duplicated(["record_id", "_ckey"], keep="first")
    dup2 = cur.duplicated(["record_id", "emotion_construct", "comparison", "bias_construct", "es_type", "es_value"],
                          keep="first")
    for _, r in cur[dup1 | dup2].iterrows():
        problems.append({"record_id": r["record_id"], "contrast_id": r["contrast_id"],
                         "issue": "duplicate contrast removed"})
    cur = cur[~(dup1 | dup2)].drop(columns="_ckey")

    # The Stage 18.6 rules, applied to the converted rows exactly as 06 applies them.
    chk = cur.copy()
    for c in ["year", "n_total", "n1", "n2", "es_value", "es_aux", "outcome_direction"]:
        chk[c] = pd.to_numeric(chk[c].replace("", np.nan), errors="coerce")
    v6_problems = v6.validate_table(chk.reset_index(drop=True), blocks, fams)
    bad_idx = {p["row"] for p in v6_problems}
    for p in v6_problems:
        r = cur.iloc[p["row"]]
        problems.append({"record_id": r["record_id"], "contrast_id": r["contrast_id"], "issue": "06: " + p["issue"]})
        row_fail.setdefault(r["record_id"], []).append("06: " + p["issue"])
    cur = cur.reset_index(drop=True).drop(index=sorted(bad_idx))

    coded = set(cur["record_id"])
    rejected: dict[str, str] = {}
    for rid, d in decisions.items():
        if rid in coded:
            continue
        if d["decision"] == "excluded":
            rejected[rid] = d["reason"] or "excluded by the extraction agent (no reason given)"
        else:
            issues = sorted(set(row_fail.get(rid, ["no rows written"])))
            rejected[rid] = "included by the agent but no row passed validation: " + "; ".join(issues)[:300]
    pending = sorted({rid for ids in batch_members.values() for rid in ids} - set(decisions) - base_ids)
    rows_without_decision = sorted(coded - set(decisions))
    for rid in rows_without_decision:
        problems.append({"record_id": rid, "issue": "rows kept but no decision line; treated as included"})

    out_dir.mkdir(parents=True, exist_ok=True)
    cur = cur.assign(bias_family=cur["bias_family"].fillna(""))
    for c in OUT_COLS:
        if c not in cur:
            cur[c] = ""
    n_agent_rows = len(cur)
    for c in OUT_COLS:
        if c not in base:
            base[c] = ""
    cur = pd.concat([base[OUT_COLS], cur[OUT_COLS]], ignore_index=True)
    cur[OUT_COLS].to_csv(out_dir / "extractions_curated.tsv", sep="\t", index=False)
    rejected = {**base_rejected, **rejected}
    with open(out_dir / "extraction_rejected.txt", "w") as fh:
        fh.write(REJECTED_HEADER)
        for rid in sorted(rejected):
            fh.write(f"{rid}  # {rejected[rid].replace(chr(10), ' ')}\n")

    summary = {
        "min_codability": args.min_codability,
        "n_records_in_batches": int(n_all_members),
        "n_records_at_or_above_threshold": int(sum(len(ids) for ids in batch_members.values())),
        "n_records_read_below_threshold_not_used": len(below_read),
        "n_base_records_coded": int(base["record_id"].nunique()),
        "n_base_rows": int(len(base)),
        "n_base_records_rejected": len(base_rejected),
        "n_agent_records_skipped_as_base": len(n_agent_skipped_base),
        "n_agent_rows_kept": int(n_agent_rows),
        "n_batches_with_output": len(tsvs),
        "n_records_with_decision": len(decisions),
        "n_records_included": int(cur["record_id"].nunique()),
        "n_new_records_included": len(coded),
        "n_records_rejected": len(rejected),
        "n_records_pending_no_decision": len(pending),
        "n_rows_read": int(n_rows_read),
        "n_rows_passing_row_rules": int(n_before),
        "n_rows_kept": int(len(cur)),
        "n_problems": len(problems),
        "rejection_codes": pd.Series([v.split(":")[0].strip() for v in rejected.values()]).value_counts().to_dict(),
        "rows_by_es_type": cur["es_type"].value_counts().to_dict(),
        "rows_with_flags": int((cur["ingest_flags"] != "").sum()),
        "pending_records": pending[:200],
        "out_dir": str(out_dir.resolve().relative_to(lib.ROOT)) if out_dir.resolve().is_relative_to(lib.ROOT)
        else "outside the repository",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "extraction_ingest_problems.json").write_text(json.dumps(problems, indent=1))
    (report_dir / "extraction_ingest_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "pending_records"}, indent=2))


if __name__ == "__main__":
    main()
