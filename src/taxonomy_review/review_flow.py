"""One PRISMA 2020 flow for the systematic review that curated the taxonomy (Supplementary Figure S1).

The review searched PsycINFO, Web of Science, the ACM Digital Library and IEEE Xplore, traced
citations, and searched OpenAlex, Semantic Scholar, Crossref and Europe PMC. The records of the
first four databases and of citation tracing are not archived at record level; their counts and
search strings are the review record kept below. The counts of the open-database searches are read
from src/review_stages/21_taxonomy_review_round2/outputs/prisma_counts.json.

The two record sets cannot be matched by DOI or title, so the counts are summed and the duplicates
are those removed within each set (the figure note says so). Exclusion reasons are merged into one
set of categories; every logged reason maps to exactly one category and every total is checked
against its parts. The figure shows single totals per box and describes the search by its
databases and search strings only.

Used by src/analysis/visualizations_v2.py (figSPRISMA_review_flow). No network access.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
PRISMA_PATH = ROOT / "src/review_stages/21_taxonomy_review_round2/outputs/prisma_counts.json"

# Review record of the PsycINFO, Web of Science, ACM Digital Library and IEEE Xplore searches and
# of citation tracing (not archived at record level; moved here from figSPRISMA_review_flow).
SUBSCRIPTION_RECORD = {
    "n_db": 716,
    "n_cite": 63,
    "n_after_dedup": 712,
    "ta_excl": [("Out of scope", 301), ("No bias construct", 141), ("Duplicates", 49)],
    "n_fulltext": 221,
    "ft_excl": [("No cyber-relevant decision function", 41),
                ("Insufficient mechanistic grounding", 35),
                ("Ambiguous construct boundary", 18)],
    "n_sources": 127,
    "q1": ("“cognitive bias*” OR “heuristic*” OR “dual-process”) AND "
           "(“information security” OR “cybersecurity” OR “security behavior” "
           "OR “online deception”)"),
    "q2": "(affect* OR emotion* OR mood*) AND (security* OR cyber*) AND (decision* OR judgment* OR susceptibility)",
}

DATABASE_PROSE = {"openalex": "OpenAlex", "semanticscholar": "Semantic Scholar",
                  "crossref": "Crossref", "europepmc": "Europe PMC"}

# Merged exclusion categories. Keys "R:<label>" are the reasons of SUBSCRIPTION_RECORD; S1-S7 and
# E2-E4 are the rule codes logged in prisma_counts.json.
SCREEN_CATEGORIES = [
    ("Outside the review scope: no security, online or automation decision by people",
     ["R:Out of scope", "S4", "S7"]),
    ("No bias construct named", ["R:No bias construct", "S5"]),
    ("Not in English", ["S2"]),
    ("Non-research record type or no title", ["S1", "S3"]),
    ("Technical or statistical sense of bias only", ["S6"]),
    ("Duplicates found at screening", ["R:Duplicates"]),
]
ELIGIBILITY_CATEGORIES = [
    ("No named bias construct verified", ["E4"]),
    ("No human judgment or decision study", ["E2"]),
    ("No cyber or online decision context", ["R:No cyber-relevant decision function", "E3"]),
    ("Ungrounded or ambiguous construct",
     ["R:Insufficient mechanistic grounding", "R:Ambiguous construct boundary"]),
]

# Layout for the shared renderer (_prisma_flow in visualizations_v2.py). The figure is set at
# \textwidth (6.27 in on A4 with 2.54 cm margins); the saved canvas of about 6.3 in keeps the
# 7.2 pt body text at about 7.16 pt on the page.
BANDS = [("Identification", 0, 0), ("Screening", 1, 3), ("Included", 4, 5)]
LAYOUT = {"width": 6.1, "side_w": 2.5, "fs_head": 7.7, "fs_body": 7.2}
TEXTWIDTH_IN = (210 - 2 * 25.4) / 25.4
MIN_EFFECTIVE_PT = 7.0

# The review is one review, described by its databases and search strings.
SEQUENCE_WORDS = [r"\bround", r"first[- ]set", r"second[- ]set", r"second search", r"\bexpanded\b",
                  r"added later", r"\bupdated\b", r"previous version", r"\brevised\b", r"\bextended\b"]
FORBIDDEN_TERMS = [r"query[- ]grid", r"(?<![\d.,])388(?![\d]|[.,]\d)", r"×\s*10\b"]


class ReviewFlowError(RuntimeError):
    """A count, category or text of the review flow does not add up or is not allowed."""


def load_prisma(path: Path = PRISMA_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _merge(logged: dict, categories: list, what: str) -> list:
    used = [k for _, keys in categories for k in keys]
    twice = sorted({k for k in used if used.count(k) > 1})
    unmapped = sorted(set(logged) - set(used))
    unknown = sorted(set(used) - set(logged))
    if twice or unmapped or unknown:
        raise ReviewFlowError(f"{what} categories do not cover the logged reasons exactly "
                              f"(mapped twice {twice}, unmapped {unmapped}, not logged {unknown})")
    merged = [(label, sum(logged[k] for k in keys)) for label, keys in categories]
    return sorted(merged, key=lambda kv: -kv[1])


def combined_flow(prisma: Optional[dict] = None) -> dict:
    """Counts of the single review flow, with every total checked against its parts."""
    p = prisma if prisma is not None else load_prisma()
    r = SUBSCRIPTION_RECORD
    ident, scr = p["identification"], p["screening_title_abstract"]
    ret, elig, inc = p["retrieval"], p["eligibility_abstract_level"], p["included"]

    screen_logged = {f"R:{k}": v for k, v in r["ta_excl"]}
    for k, v in scr["excluded_by_reason"].items():           # title-only variants fold into their rule
        code = k.split()[0]
        screen_logged[code] = screen_logged.get(code, 0) + v
    elig_logged = {f"R:{k}": v for k, v in r["ft_excl"]}
    elig_logged.update({k.split()[0]: v for k, v in elig["excluded_by_reason"].items()})

    n_dupes_sub = r["n_db"] + r["n_cite"] - r["n_after_dedup"]
    c = {
        "db_sub": r["n_db"], "cite": r["n_cite"],
        "db_open": dict(sorted(ident["records_identified_by_database"].items(), key=lambda kv: -kv[1])),
        "identified": r["n_db"] + r["n_cite"] + ident["records_identified_total"],
        "dupes": n_dupes_sub + ident["duplicates_removed_across_databases"],
        "screened": r["n_after_dedup"] + scr["records_screened"],
        "screen_excl": sum(v for _, v in r["ta_excl"]) + scr["records_excluded"],
        "screen_reasons": _merge(screen_logged, SCREEN_CATEGORIES, "screening"),
        "sought": r["n_fulltext"] + ret["reports_sought_abstract_level"],
        "not_retrieved": ret["reports_not_retrieved"], "not_assessed": ret["reports_not_assessed"],
        "assessed": r["n_fulltext"] + elig["reports_assessed"],
        "elig_excl": sum(v for _, v in r["ft_excl"]) + elig["reports_excluded"],
        "elig_reasons": _merge(elig_logged, ELIGIBILITY_CATEGORIES, "eligibility"),
        "included": r["n_sources"] + inc["sources_included_abstract_level"],
        "mentions": inc["verified_construct_mentions_in_included_sources"],
    }
    checks = [
        (r["n_after_dedup"] - sum(v for _, v in r["ta_excl"]) == r["n_fulltext"],
         "record: screened - excluded = full texts"),
        (r["n_fulltext"] - sum(v for _, v in r["ft_excl"]) == r["n_sources"],
         "record: full texts - excluded = sources"),
        (ident["records_identified_total"] == sum(c["db_open"].values()),
         "open databases sum to their total"),
        (c["identified"] == c["db_sub"] + c["cite"] + sum(c["db_open"].values()),
         "identified = databases + citation tracing"),
        (c["identified"] - c["dupes"] == c["screened"], "identified - duplicates = screened"),
        (c["screened"] - c["screen_excl"] == c["sought"], "screened - excluded = sought"),
        (sum(v for _, v in c["screen_reasons"]) == c["screen_excl"], "screening reasons sum"),
        (c["sought"] - c["not_retrieved"] - c["not_assessed"] == c["assessed"],
         "sought - not retrieved - not assessed = assessed"),
        (c["assessed"] - c["elig_excl"] == c["included"], "assessed - excluded = included"),
        (sum(v for _, v in c["elig_reasons"]) == c["elig_excl"], "eligibility reasons sum"),
    ]
    failed = [name for ok, name in checks if not ok]
    if failed:
        raise ReviewFlowError("review counts do not add up: " + "; ".join(failed))
    return c


def _nb(text: str) -> str:
    """Keep multi-word database names on one line in the diagram."""
    for name in ("Web of Science", "ACM Digital Library", "IEEE Xplore", "Semantic Scholar", "Europe PMC"):
        text = text.replace(name, name.replace(" ", " "))
    return text


def flow_rows(c: dict, n_leaf: int, n_clusters: int, n_families: int) -> list[dict]:
    """Rows for _prisma_flow: one review, single totals per box."""
    r = SUBSCRIPTION_RECORD
    rows = [
        {"head": f"Records identified (n = {c['identified']:,})",
         "body": [_nb(f"PsycINFO, Web of Science, ACM Digital Library and IEEE Xplore (n = {c['db_sub']:,})"),
                  "; ".join(_nb(f"{DATABASE_PROSE[k]} (n = {v:,})") for k, v in c["db_open"].items()),
                  f"Citation tracing and reference lists (n = {c['cite']:,})",
                  ("gap",),
                  ("muted", f"({r['q1']}; {r['q2']}")],
         "side": {"head": f"Records removed before screening (n = {c['dupes']:,})",
                  "body": ["Duplicates, automated deduplication"]}},
        {"head": f"Records screened (n = {c['screened']:,})",
         "body": ["Title and abstract, explicit exclusion rules"],
         "side": {"head": f"Records excluded (n = {c['screen_excl']:,})",
                  "body": [f"{k} (n = {v:,})" for k, v in c["screen_reasons"]]}},
        {"head": f"Reports sought for retrieval (n = {c['sought']:,})",
         "side": {"head": f"Reports not assessed (n = {c['not_retrieved'] + c['not_assessed']:,})",
                  "body": [f"Abstract not retrievable (n = {c['not_retrieved']:,})",
                           f"Extraction budget reached (n = {c['not_assessed']:,})"]}},
        {"head": f"Reports assessed for eligibility (n = {c['assessed']:,})",
         "body": ["Title and abstract, full text where retrieved; constructs extracted with a "
                  "language model, each name verified verbatim in the title or abstract"],
         "side": {"head": f"Reports excluded (n = {c['elig_excl']:,})",
                  "body": [f"{k} (n = {v:,})" for k, v in c["elig_reasons"]]}},
        {"head": f"Sources included (n = {c['included']:,})",
         "body": [f"With {c['mentions']:,} verified construct mentions"]},
        {"head": f"Taxonomy: {n_leaf} leaf biases, {n_clusters} clusters, {n_families} families",
         "highlight": True,
         "side": {"kind": "note", "head": "Manual curation",
                  "body": ["Against the draft hierarchy; families held fixed"]}},
    ]
    check_text(rows)
    return rows


def check_text(rows: list[dict]) -> None:
    for row in rows:
        blob = json.dumps(row, ensure_ascii=False)
        bad = [w for w in SEQUENCE_WORDS + FORBIDDEN_TERMS if re.search(w, blob, re.I)]
        if bad:
            raise ReviewFlowError(f"review-flow text not allowed ({bad}): {row['head']}")


def effective_body_pt(png_path: Path, dpi: int = 300) -> float:
    """Body text size on the page when the saved figure is set at \\textwidth."""
    from PIL import Image
    with Image.open(png_path) as im:
        width_in = im.size[0] / dpi
    return LAYOUT["fs_body"] * TEXTWIDTH_IN / width_in
