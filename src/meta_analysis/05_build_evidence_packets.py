"""Stage 18.5 - Evidence-packet construction for full-record extraction.

Turns each retrieved report into a compact, extraction-ready packet: the
bibliographic header, the provisional construct assignments, the sample-size
evidence, design markers, and every statistic-bearing result sentence with its
numbers already parsed into a structured form.

Parsing the numbers mechanically matters for two reasons. It removes
transcription error from the most error-prone part of manual extraction, and it
lets result sentences be ranked by whether they actually carry a usable
statistic for a focal contrast rather than by keyword overlap alone. The
judgments that remain, namely which contrast is the focal one, which lexicon
block and taxonomy family it maps onto, which direction counts as amplification,
and whether the outcome is a bias measure at all, are made by the human coder
reading the packet.

Usage:  python3 src/meta_analysis/05_build_evidence_packets.py [--limit 4500]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

CACHE = lib.OUT / "_fulltext_cache"
SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\[])")

# ── Structured statistic grammar ──────────────────────────────────────────────
# Each pattern yields a normalised (type, value, aux) triple. `aux` carries the
# denominator degrees of freedom or sample size the conversion needs.

NUM = r"[-+]?\d*\.?\d+"
STAT_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("f", re.compile(rf"\bF\s*\(\s*(\d+)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*[=<>]\s*({NUM})")),
    ("t", re.compile(rf"\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*[=<>]\s*({NUM})")),
    ("eta2p", re.compile(
        rf"(?:partial\s+)?(?:η|eta|ηp|ρ)\s*[_ ]?p?\s*(?:2|²|\^2|\s*squared|-squared)\s*[=<>]\s*({NUM})",
        re.I)),
    ("d", re.compile(rf"(?:Cohen'?s\s*)?\bd\s*[=<>]\s*({NUM})")),
    ("g", re.compile(rf"(?:Hedges'?\s*)?\bg\s*[=<>]\s*({NUM})")),
    ("r", re.compile(rf"\br\s*(?:\(\s*(\d+)\s*\))?\s*[=<>]\s*({NUM})")),
    ("or", re.compile(rf"\b(?:OR|odds\s+ratio)\s*[=<>]\s*({NUM})", re.I)),
    ("beta", re.compile(rf"(?:β|beta|standardi[sz]ed\s+(?:regression\s+)?(?:coefficient|beta))\s*"
                        rf"(?:=|\bwas\b)\s*({NUM})", re.I)),
    ("z", re.compile(rf"\bz\s*[=<>]\s*({NUM})")),
    ("chi2", re.compile(rf"(?:χ2|χ²|chi-?square[d]?)\s*\(\s*(\d+)[^)]*\)\s*[=<>]\s*({NUM})", re.I)),
]
P_RE = re.compile(r"\bp\s*(?:-?\s*value\s*)?([<>=]{1,2})\s*(\.\d+|0\.\d+|\d\.\d+)", re.I)
N_RE = re.compile(r"\b[Nn]\s*=\s*(\d{1,3}(?:,\d{3})*|\d{2,6})\b")
NPART_RE = re.compile(
    r"\b(\d{2,6})\s+(?:participants|adults|students|undergraduates|respondents|volunteers|"
    r"subjects|users|employees|patients|individuals|men|women|children|dyads|consumers)\b", re.I)

STAT_ANY = re.compile("|".join(p.pattern for _, p in STAT_PATTERNS) + r"|95%\s*CI", re.I)

# ── Content cues ──────────────────────────────────────────────────────────────

OUTCOME_RE = re.compile(
    r"bias|judg|decision|choice|risk|evaluat|recall|memor|attention|trust|credibilit|conform|"
    r"complian|persuas|discount|framing|anchor|overconfiden|disclos|suscept|accuracy|belief|"
    r"heuristic|willingness|preference|estimat|rating|detect|endors|attribut|confidence|"
    r"intention|purchase|donat|deceiv|misinformation|fake|scam|phish", re.I)
EMOTION_RE = re.compile(
    r"anger|angry|fear|anxi|sad|disgust|happ|joy|guilt|sham|embarrass|pride|gratitude|awe|"
    r"nostalg|envy|jealous|contempt|stress|frustrat|lonel|bored|hope|relief|excite|calm|mood|"
    r"affect|emotion|arousal|valence|neutral condition|neutral group|prime|induc|regret|"
    r"threat|depriv|fatigue|craving|outrage|elicit", re.I)
MANIP_CHECK_RE = re.compile(
    r"manipulation check|as intended|induction (was |procedure )?(successful|effective|worked)|"
    r"rated their (mood|arousal|valence)|(valence|arousal) (significantly )?differed|"
    r"cronbach|reliabilit(y|ies) (of|was|were)|factor loading|test of normality|"
    r"levene|mauchly|shapiro", re.I)
DESIGN_RE = {
    "between": re.compile(r"between-?subjects?|randomly assigned to (one of )?(two|three|four|\d+)|"
                          r"random(ly)? allocat|two (experimental )?(conditions|groups)", re.I),
    "within": re.compile(r"within-?subjects?|repeated[- ]measures|counterbalanc|each participant "
                         r"(completed|received|saw) (all|both)", re.I),
    "correlational": re.compile(r"correlational|cross-?sectional|survey (study|design)|"
                                r"questionnaire study|regressed|hierarchical (multiple )?regression", re.I),
}
INDUCTION_RE = {
    "film": re.compile(r"film clip|video clip|movie clip|film-?induced", re.I),
    "imagery": re.compile(r"guided imagery|imagine|visuali[sz]ation task", re.I),
    "recall": re.compile(r"autobiographical (recall|memory)|write about a time|recall(ed)? an? (event|episode)", re.I),
    "music": re.compile(r"music(al)? (induction|mood)|listened to (music|a piece)", re.I),
    "vignette": re.compile(r"vignette|scenario description|hypothetical scenario", re.I),
    "task": re.compile(r"IAPS|affective picture|emotional (pictures|images|faces)|priming task", re.I),
    "stress_protocol": re.compile(r"Trier Social Stress|TSST|cold pressor|socially evaluated", re.I),
    "social": re.compile(r"Cyberball|social exclusion paradigm|ostraci[sz]", re.I),
    "feedback": re.compile(r"(false|bogus|performance) feedback", re.I),
    "measured": re.compile(r"PANAS|STAI|BDI|self-?reported (mood|affect|anxiety)|trait (anxiety|anger)|"
                           r"state anxiety inventory", re.I),
}
SECTION_RESULTS = re.compile(r"\bresults?\b", re.I)


def parse_stats(sent: str) -> list[dict]:
    """Return every statistic in a sentence, normalised to (type, value, aux)."""
    out: list[dict] = []
    for kind, pat in STAT_PATTERNS:
        for m in pat.finditer(sent):
            g = [x for x in m.groups() if x is not None]
            try:
                if kind == "f":
                    out.append({"type": "f", "value": float(g[2]), "aux": float(g[1]), "df1": float(g[0])})
                elif kind == "t":
                    out.append({"type": "t", "value": float(g[1]), "aux": float(g[0])})
                elif kind == "chi2":
                    out.append({"type": "chi2", "value": float(g[1]), "aux": float(g[0])})
                elif kind == "r" and len(g) == 2:
                    out.append({"type": "r", "value": float(g[1]), "aux": float(g[0])})
                else:
                    out.append({"type": kind, "value": float(g[-1]), "aux": None})
            except (ValueError, IndexError):
                continue
    pm = P_RE.search(sent)
    if pm:
        for o in out:
            o["p"] = f"{pm.group(1)}{pm.group(2)}"
    # A bare "r = .34" also matches the d and g patterns in some sentences; drop
    # duplicates that share a type and value.
    seen, uniq = set(), []
    for o in out:
        key = (o["type"], round(o["value"], 4))
        if key not in seen:
            seen.add(key)
            uniq.append(o)
    return uniq


def fmt_stats(stats: list[dict]) -> str:
    parts = []
    for s in stats[:5]:
        v = f"{s['value']:g}"
        if s["type"] == "f":
            parts.append(f"F({s.get('df1', 1):g},{s['aux']:g})={v}")
        elif s["type"] == "t":
            parts.append(f"t({s['aux']:g})={v}")
        elif s["type"] == "chi2":
            parts.append(f"chi2({s['aux']:g})={v}")
        elif s["type"] == "r" and s.get("aux"):
            parts.append(f"r({s['aux']:g})={v}")
        else:
            parts.append(f"{s['type']}={v}")
        if s.get("p"):
            parts[-1] += f",p{s['p']}"
    return "; ".join(parts)


def rank_sentences(text: str, max_n: int, min_len: int = 45, max_len: int = 460) -> list[dict]:
    """Statistic-bearing sentences ranked by focal-contrast plausibility."""
    if not text:
        return []
    cands, seen = [], set()
    for i, s in enumerate(SENT_SPLIT.split(text)):
        s = " ".join(s.split())
        if not (min_len <= len(s) <= max_len) or not STAT_ANY.search(s):
            continue
        key = s[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        stats = parse_stats(s)
        if not stats:
            continue
        has_effect = any(x["type"] in ("d", "g", "eta2p", "r", "or", "beta") for x in stats)
        has_test = any(x["type"] in ("f", "t", "z", "chi2") for x in stats)
        score = (2.2 * bool(OUTCOME_RE.search(s)) + 1.6 * bool(EMOTION_RE.search(s))
                 + 1.3 * has_effect + 0.7 * has_test
                 - 3.2 * bool(MANIP_CHECK_RE.search(s)))
        cands.append({"score": score, "order": i, "sentence": s, "stats": stats})
    cands.sort(key=lambda c: (-c["score"], c["order"]))
    return cands[:max_n]


def sample_evidence(text: str, abstract: str) -> dict:
    """Sample sizes and design/induction markers, read from the method section."""
    head = text[: 60000] if text else ""
    blob = abstract + " " + head
    ns = [int(m.group(1).replace(",", "")) for m in N_RE.finditer(blob)]
    ns += [int(m.group(1)) for m in NPART_RE.finditer(blob)]
    ns = [n for n in ns if 8 <= n <= 500000]
    counts = pd.Series(ns).value_counts() if ns else pd.Series(dtype=int)
    design = [k for k, p in DESIGN_RE.items() if p.search(blob)]
    induction = [k for k, p in INDUCTION_RE.items() if p.search(blob)]
    return {
        "n_candidates": [int(x) for x in counts.index[:8]],
        "design_markers": design,
        "induction_markers": induction,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=4500)
    ap.add_argument("--max-stats", type=int, default=16)
    args = ap.parse_args()

    screened = pd.read_parquet(lib.OUT / "03_records_screened.parquet")
    pool_ids = pd.read_parquet(lib.OUT / "04_fulltext_pool.parquet")["record_id"].tolist()
    inc = screened[screened["record_id"].isin(set(pool_ids[: args.limit]))].copy()
    order = {r: i for i, r in enumerate(pool_ids)}
    inc["_o"] = inc["record_id"].map(order)
    inc = inc.sort_values("_o")

    packets = []
    for _, r in inc.iterrows():  # noqa: PLR1702 - flat construction is clearer here
        rid = r["record_id"]
        cached = CACHE / f"{rid}.txt"
        ft = cached.read_text() if cached.exists() else ""
        ranked = rank_sentences(ft, args.max_stats) if ft else []
        abs_ranked = rank_sentences(r["abstract"], 6)
        ev = sample_evidence(ft, r["abstract"])
        packets.append({
            "record_id": rid,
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
            "abstract": r["abstract"],
            "fulltext_available": bool(ft),
            "fulltext_chars": len(ft),
            **ev,
            "abstract_stats": abs_ranked,
            "fulltext_stats": ranked,
        })

    # Codability ranking. Reading order matters at this volume: a packet that
    # carries a full text, a directly usable effect-size statistic, and a result
    # sentence naming both an affective state and a judgment outcome is far more
    # likely to yield a codable contrast than one that satisfies only the
    # title/abstract rule set. Sorting by this score puts the productive reports
    # first without excluding anything.
    for p in packets:
        cands = p["fulltext_stats"] + p["abstract_stats"]
        types = {s["type"] for c in cands for s in c["stats"]}
        n_focal = sum(1 for c in cands
                      if OUTCOME_RE.search(c["sentence"]) and EMOTION_RE.search(c["sentence"]))
        p["codability"] = float(
            3.0 * p["fulltext_available"]
            + 2.5 * bool(types & {"d", "g", "eta2p", "r", "or", "beta"})
            + 1.5 * bool(types & {"f", "t"})
            + 1.2 * min(n_focal, 4)
            + 1.0 * bool(p["n_candidates"])
            + 0.9 * bool(p["design_markers"])
            + 0.8 * min(p["core_paradigm"], 3)
            + 0.04 * p["screen_score"]
        )
    packets.sort(key=lambda p: -p["codability"])

    path = lib.OUT / "05_evidence_packets.jsonl"
    with open(path, "w") as fh:
        for p in packets:
            fh.write(json.dumps(p) + "\n")

    n_stat = sum(bool(p["abstract_stats"] or p["fulltext_stats"]) for p in packets)
    summary = {
        "n_packets": len(packets),
        "n_with_fulltext": int(sum(p["fulltext_available"] for p in packets)),
        "n_with_any_parsed_statistic": int(n_stat),
        "n_with_effect_size_statistic": int(sum(
            any(s["type"] in ("d", "g", "eta2p", "r", "or", "beta")
                for c in p["fulltext_stats"] + p["abstract_stats"] for s in c["stats"])
            for p in packets)),
        "n_with_sample_size": int(sum(bool(p["n_candidates"]) for p in packets)),
        "median_parsed_statements": float(pd.Series(
            [len(p["fulltext_stats"]) for p in packets]).median()),
        "codability_quantiles": {
            q: float(pd.Series([p["codability"] for p in packets]).quantile(v))
            for q, v in [("p10", .10), ("p50", .50), ("p90", .90)]
        },
        "n_codability_ge8": int(sum(p["codability"] >= 8.0 for p in packets)),
    }
    lib.save_json(summary, "05_evidence_summary.json")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
