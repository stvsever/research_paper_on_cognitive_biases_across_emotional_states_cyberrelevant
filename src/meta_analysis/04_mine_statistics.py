"""Stage 18.4 - Evidence-packet construction for full-record extraction.

For every record that survived title/abstract screening this stage assembles a
compact, extraction-ready evidence packet: bibliographic header, the full
abstract, the provisional construct assignments, and every statistic-bearing
sentence that can be located. Open-access full texts are retrieved from Europe
PMC (PMC OA subset) and mined for result sentences that carry both an
inferential statistic and a target construct, so that estimates reported only in
the body of a paper are not lost.

Usage:  python3 src/meta_analysis/04_mine_statistics.py [--limit 900] [--fulltext]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

STAT_RE = re.compile(
    r"("
    r"Cohen'?s?\s*d|Hedges'?\s*g|\bd\s*=\s*[-+]?\d|\bg\s*=\s*[-+]?\d|"
    r"η\s*2|ηp2|eta\s*squared|partial\s*η|"
    r"\bF\s*\(\s*\d+\s*,\s*\d+(\.\d+)?\s*\)|\bt\s*\(\s*\d+(\.\d+)?\s*\)|"
    r"\br\s*=\s*[-+]?0?\.\d|\bβ\s*=\s*[-+]?0?\.\d|\bb\s*=\s*[-+]?\d|"
    r"odds\s*ratio|\bOR\s*=\s*\d|\bz\s*=\s*[-+]?\d|χ2|chi-square|"
    r"\bp\s*[<>=]\s*\.?\d|95%\s*CI|standardi[sz]ed\s*mean\s*difference"
    r")",
    re.IGNORECASE,
)
N_RE = re.compile(r"\b[Nn]\s*=\s*(\d{2,5})\b")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def find_pmcid(row: pd.Series) -> str:
    pmc = str(row.get("pmcid") or "")
    if pmc.startswith("PMC"):
        return pmc
    doi = str(row.get("doi") or "")
    if not doi:
        return ""
    try:
        r = requests.get(
            EPMC_SEARCH,
            params={"query": f'DOI:"{doi}"', "format": "json", "pageSize": 1, "resultType": "lite"},
            timeout=45,
        )
        res = r.json().get("resultList", {}).get("result", [])
        if res and res[0].get("isOpenAccess") == "Y":
            return res[0].get("pmcid") or ""
    except Exception:  # noqa: BLE001
        return ""
    return ""


FT_CACHE = lib.OUT / "_fulltext_cache"


def fetch_fulltext(pmcid: str) -> str:
    FT_CACHE.mkdir(parents=True, exist_ok=True)
    cached = FT_CACHE / f"{pmcid}.txt"
    if cached.exists():
        return cached.read_text()
    try:
        r = requests.get(EPMC_FULLTEXT.format(pmcid=pmcid), timeout=75)
        if r.status_code != 200:
            return ""
        txt = re.sub(r"<[^>]+>", " ", r.text)
        txt = re.sub(r"\s+", " ", txt)
        cached.write_text(txt)
        return txt
    except Exception:  # noqa: BLE001
        return ""


OUTCOME_RE = re.compile(
    r"bias|judg|decision|choice|risk|evaluat|recall|memor|attention|trust|credibilit|conform|"
    r"complian|persuas|discount|framing|anchor|overconfiden|disclos|suscept|accuracy|belief|"
    r"heuristic|willingness|preference|estimat|rating|detect|endorse|attribut|confidence",
    re.IGNORECASE)
EMOTION_RE = re.compile(
    r"anger|angry|fear|anxi|sad|disgust|happ|joy|guilt|sham|embarrass|pride|gratitude|awe|"
    r"nostalg|envy|jealous|contempt|stress|frustrat|lonel|bored|hope|relief|excite|calm|mood|"
    r"affect|emotion|arousal|valence|neutral condition|prime",
    re.IGNORECASE)
MANIP_CHECK_RE = re.compile(
    r"manipulation check|as intended|rated their (mood|arousal|valence)|"
    r"induction (was |procedure )?(successful|effective|worked)|"
    r"(valence|arousal) (significantly )?differed among",
    re.IGNORECASE)


def stat_sentences(text: str, max_n: int = 14, min_len: int = 40, max_len: int = 420) -> list[str]:
    """Statistic-bearing sentences, ranked so that sentences reporting the focal
    outcome outrank manipulation checks."""
    if not text:
        return []
    cands, seen = [], set()
    for s in SENT_SPLIT.split(text):
        s = s.strip()
        if not (min_len <= len(s) <= max_len) or not STAT_RE.search(s):
            continue
        key = s[:90].lower()
        if key in seen:
            continue
        seen.add(key)
        score = 2.0 * bool(OUTCOME_RE.search(s)) + 1.0 * bool(EMOTION_RE.search(s))
        score += 1.0 * bool(re.search(r"cohen|hedges|\bd\s*=|η|eta|odds ratio|\bOR\s*=", s, re.I))
        score -= 2.5 * bool(MANIP_CHECK_RE.search(s))
        cands.append((score, len(cands), s))
    cands.sort(key=lambda t: (-t[0], t[1]))
    return [c[2] for c in cands[:max_n]]


def sample_sentences(text: str, max_n: int = 3) -> list[str]:
    if not text:
        return []
    out = []
    for s in SENT_SPLIT.split(text):
        if N_RE.search(s) and 30 <= len(s) <= 350:
            out.append(s.strip())
        if len(out) >= max_n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=900, help="Maximum records to package")
    ap.add_argument("--per-family", type=int, default=60, help="Top records guaranteed per bias family")
    ap.add_argument("--per-block", type=int, default=12, help="Top records guaranteed per emotion block")
    ap.add_argument("--fulltext", action="store_true", help="Retrieve OA full texts from Europe PMC")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    df = pd.read_parquet(lib.OUT / "03_records_screened.parquet")
    pool = df[df["screen_decision"] == "include"].copy()
    pool["has_quant"] = (pool["n_quant"] > 0).astype(int)
    pool["is_predictor_design"] = (pool["n_predictor"] > 0).astype(int)
    pool["core"] = pool["n_core_paradigm"].clip(upper=4)
    pool = pool.sort_values(["core", "has_quant", "score"], ascending=[False, False, False])

    # Stratified selection: guarantee depth in every bias family and breadth
    # across the emotion-construct space before filling on overall rank.
    keep: list[str] = []
    for fam, grp in pool.groupby("top_bias_family"):
        keep += grp["record_id"].head(args.per_family).tolist()
    exploded = pool.explode("emotion_blocks")
    for blk, grp in exploded.groupby("emotion_blocks"):
        keep += grp["record_id"].head(args.per_block).tolist()
    keep = list(dict.fromkeys(keep))
    rest = [r for r in pool["record_id"] if r not in set(keep)]
    keep += rest[: max(0, args.limit - len(keep))]
    inc = pool[pool["record_id"].isin(set(keep[: args.limit]))].copy()
    inc = inc.sort_values(["core", "has_quant", "score"], ascending=[False, False, False])
    print(f"Packaging {len(inc)} records selected from {len(pool)} screened-in "
          f"({int((inc['core'] > 0).sum())} match a core emotion-to-judgment paradigm, "
          f"{int(inc['has_quant'].sum())} report a statistic in the abstract; "
          f"{inc['top_bias_family'].nunique()} families, "
          f"{len(set(b for bs in inc['emotion_blocks'] for b in bs))} emotion blocks)")

    ft_map: dict[str, str] = {}
    if args.fulltext:
        t0 = time.time()

        def _job(row):
            pmcid = find_pmcid(row)
            if not pmcid:
                return row["record_id"], ""
            return row["record_id"], fetch_fulltext(pmcid)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_job, r) for _, r in inc.iterrows()]
            for i, f in enumerate(as_completed(futs), 1):
                rid, txt = f.result()
                if txt:
                    ft_map[rid] = txt
                if i % 50 == 0 or i == len(inc):
                    print(f"  full text {i}/{len(inc)} | {len(ft_map)} retrieved | {time.time()-t0:.0f}s",
                          flush=True)

    packets = []
    for _, r in inc.iterrows():
        ft = ft_map.get(r["record_id"], "")
        pkt = {
            "record_id": r["record_id"],
            "doi": r["doi"],
            "first_author": r["first_author"],
            "year": None if pd.isna(r["year"]) else int(r["year"]),
            "title": r["title"],
            "venue": r["venue"],
            "citations": int(r["citations"]),
            "screen_score": float(r["score"]),
            "emotion_blocks": list(r["emotion_blocks"]),
            "bias_families": list(r["bias_families"]),
            "top_bias_family": r["top_bias_family"],
            "cyber_context": int(r["n_cyber"]) > 0,
            "predictor_design": int(r["n_predictor"]) > 0,
            "core_paradigm": int(r["n_core_paradigm"]),
            "predictor_terms": list(r["predictor_terms"]),
            "abstract": r["abstract"],
            "abstract_stats": stat_sentences(r["abstract"], max_n=8),
            "fulltext_available": bool(ft),
            "fulltext_stats": stat_sentences(ft, max_n=14) if ft else [],
            "fulltext_samples": sample_sentences(ft) if ft else [],
        }
        packets.append(pkt)

    path = lib.OUT / "04_evidence_packets.jsonl"
    with open(path, "w") as fh:
        for p in packets:
            fh.write(json.dumps(p) + "\n")

    summary = {
        "n_packets": len(packets),
        "n_with_fulltext": int(sum(p["fulltext_available"] for p in packets)),
        "n_with_any_statistic": int(sum(bool(p["abstract_stats"] or p["fulltext_stats"]) for p in packets)),
        "n_with_abstract_statistic": int(sum(bool(p["abstract_stats"]) for p in packets)),
        "median_fulltext_stats": float(pd.Series([len(p["fulltext_stats"]) for p in packets]).median()),
    }
    lib.save_json(summary, "04_evidence_summary.json")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
