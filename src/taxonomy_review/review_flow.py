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
# Catalogue-term search of the open databases (generic bias terms and named constructs of established
# catalogues crossed with the decision-context blocks).
PRISMA_PATH_CAT = ROOT / "src/review_stages/24_taxonomy_review_round3/outputs/prisma_counts.json"
STAGES = ("21_taxonomy_review_round2", "24_taxonomy_review_round3")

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
    ("Only generic, single-word or trait terms named", ["S8"]),
    ("Duplicates found at screening", ["R:Duplicates"]),
]
ELIGIBILITY_CATEGORIES = [
    ("No named bias construct verified", ["E4"]),
    ("No human judgment or decision study", ["E2"]),
    ("Not an empirical study or review", ["E5"]),
    ("No cyber or online decision context", ["R:No cyber-relevant decision function", "E3"]),
    ("Ungrounded or ambiguous construct",
     ["R:Insufficient mechanistic grounding", "R:Ambiguous construct boundary"]),
]

# Layout for the shared renderer (_prisma_flow in visualizations_v2.py). The figure is set at
# \textwidth (6.27 in on A4 with 2.54 cm margins); the saved canvas of about 6.3 in keeps the
# 7.2 pt body text at about 7.16 pt on the page.
BANDS = [("Identification", 0, 0), ("Screening", 1, 2), ("Included", 3, 4)]
LAYOUT = {"width": 6.1, "side_w": 2.5, "fs_head": 7.7, "fs_body": 7.2}
TEXTWIDTH_IN = (210 - 2 * 25.4) / 25.4
MIN_EFFECTIVE_PT = 7.0

# The review is one review, described by its databases and search strings.
SEQUENCE_WORDS = [r"\bround", r"first[- ]set", r"second[- ]set", r"second search", r"\bexpanded\b",
                  r"added later", r"\bupdated\b", r"previous version", r"\brevised\b", r"\bextended\b"]
FORBIDDEN_TERMS = [r"budget", r"query[- ]grid", r"(?<![\d.,])388(?![\d]|[.,]\d)", r"×\s*10\b"]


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
    q = load_prisma(PRISMA_PATH_CAT)
    r = SUBSCRIPTION_RECORD
    ident, scr = p["identification"], p["screening_title_abstract"]
    ret, elig, inc = p["retrieval"], p["eligibility_abstract_level"], p["included"]
    qi, qs, qr, qe, qn = (q["identification"], q["screening_title_abstract"], q["retrieval"],
                          q["eligibility_abstract_level"], q["included"])
    q8 = q["screening_specific_construct"]

    screen_logged = {f"R:{k}": v for k, v in r["ta_excl"]}
    for d in (scr["excluded_by_reason"], qs["excluded_by_reason"]):   # title-only variants fold into their rule
        for k, v in d.items():
            code = k.split()[0]
            screen_logged[code] = screen_logged.get(code, 0) + v
    screen_logged["S8"] = q8["records_excluded"]
    elig_logged = {f"R:{k}": v for k, v in r["ft_excl"]}
    for d in (elig["excluded_by_reason"], qe["excluded_by_reason"]):
        for k, v in d.items():
            elig_logged[k.split()[0]] = elig_logged.get(k.split()[0], 0) + v
    db_open: dict[str, int] = {}
    for d in (ident["records_identified_by_database"], qi["records_identified_by_database"]):
        for k, v in d.items():
            db_open[k] = db_open.get(k, 0) + v

    n_dupes_sub = r["n_db"] + r["n_cite"] - r["n_after_dedup"]
    n_inc = r["n_sources"] + inc["sources_included_abstract_level"] + qn["sources_included_abstract_level"]
    c = {
        "db_sub": r["n_db"], "cite": r["n_cite"],
        "db_open": dict(sorted(db_open.items(), key=lambda kv: -kv[1])),
        "identified": r["n_db"] + r["n_cite"] + ident["records_identified_total"] + qi["records_identified_total"],
        "dupes": n_dupes_sub + ident["duplicates_removed_across_databases"] + qi["duplicates_removed_across_databases"],
        "screened": r["n_after_dedup"] + scr["records_screened"] + qs["records_screened"],
        "screen_excl": (sum(v for _, v in r["ta_excl"]) + scr["records_excluded"] + qs["records_excluded"]
                        + q8["records_excluded"]),
        "screen_reasons": _merge(screen_logged, SCREEN_CATEGORIES, "screening"),
        "sought": r["n_fulltext"] + ret["reports_sought_abstract_level"] + qr["reports_sought_abstract_level"],
        "not_retrieved": ret["reports_not_retrieved"] + qr["reports_not_retrieved"],
        "not_assessed": ret["reports_not_assessed"] + qe["reports_not_assessed"],
        "assessed": r["n_fulltext"] + elig["reports_assessed"] + qe["reports_assessed"],
        "elig_excl": sum(v for _, v in r["ft_excl"]) + elig["reports_excluded"] + qe["reports_excluded"],
        "elig_reasons": _merge(elig_logged, ELIGIBILITY_CATEGORIES, "eligibility"),
        "inclusions": n_inc,
        "included": n_inc - cross_strand_overlap(),
        "mentions": inc["verified_construct_mentions_in_included_sources"] + _catalogue_mentions(),
    }
    checks = [
        (r["n_after_dedup"] - sum(v for _, v in r["ta_excl"]) == r["n_fulltext"],
         "record: screened - excluded = full texts"),
        (r["n_fulltext"] - sum(v for _, v in r["ft_excl"]) == r["n_sources"],
         "record: full texts - excluded = sources"),
        (ident["records_identified_total"] + qi["records_identified_total"] == sum(c["db_open"].values()),
         "open databases sum to their total"),
        (c["identified"] == c["db_sub"] + c["cite"] + sum(c["db_open"].values()),
         "identified = databases + citation tracing"),
        (c["identified"] - c["dupes"] == c["screened"], "identified - duplicates = screened"),
        (c["screened"] - c["screen_excl"] == c["sought"], "screened - excluded = sought"),
        (sum(v for _, v in c["screen_reasons"]) == c["screen_excl"], "screening reasons sum"),
        (c["sought"] - c["not_retrieved"] - c["not_assessed"] == c["assessed"],
         "sought - not retrieved - not assessed = assessed"),
        (c["assessed"] - c["elig_excl"] == c["inclusions"], "assessed - excluded = inclusions"),
        (sum(v for _, v in c["elig_reasons"]) == c["elig_excl"], "eligibility reasons sum"),
    ]
    failed = [name for ok, name in checks if not ok]
    if failed:
        raise ReviewFlowError("review counts do not add up: " + "; ".join(failed))
    return c


def _key(doi: str, title: str) -> str:
    return doi.lower() if doi else "t:" + re.sub(r"[^a-z0-9]", "", str(title).lower())[:120]


def _included_keys(stage: str) -> set[str]:
    import pandas as pd
    out = ROOT / "src/review_stages" / stage / "outputs"
    rec = pd.read_csv(out / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    el = pd.read_csv(out / "eligibility_log.csv", dtype=str, keep_default_na=False)
    return {_key(rec.at[i, "doi"], rec.at[i, "title"]) for i in el[el.decision == "include"].record_id if i in rec.index}


def cross_strand_overlap() -> int:
    """Inclusions counted twice: the same source (DOI, else normalised title) included by both open-database
    searches, plus repeated keys within a search. The record tables are not in the repository; without them
    the count stored in the catalogue-term search's prisma_counts.json is used."""
    import pandas as pd
    stored = load_prisma(PRISMA_PATH_CAT).get("included", {}).get("inclusions_counted_once_across_searches")
    if not all((ROOT / "src/review_stages" / st / "outputs" / "records.csv.gz").exists() for st in STAGES):
        if stored is None:
            raise ReviewFlowError("record tables missing and no stored overlap count")
        return int(stored)
    n_rows = 0
    keys: set[str] = set()
    for st in STAGES:
        el = pd.read_csv(ROOT / "src/review_stages" / st / "outputs" / "eligibility_log.csv", dtype=str,
                         keep_default_na=False)
        n_rows += int((el.decision == "include").sum())
        keys |= _included_keys(st)
    return n_rows - len(keys)


def _catalogue_mentions() -> int:
    """Verified construct mentions in the included sources of the catalogue-term search."""
    import pandas as pd
    out = ROOT / "src/review_stages" / STAGES[1] / "outputs"
    if not (out / "extraction.jsonl").exists():   # not in the repository: use the stored count
        return int(load_prisma(PRISMA_PATH_CAT)["included"]["verified_construct_mentions_in_included_sources"])
    el = pd.read_csv(out / "eligibility_log.csv", dtype=str, keep_default_na=False)
    inc = set(el[el.decision == "include"].record_id)
    n = 0
    with open(out / "extraction.jsonl", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["record_id"] in inc:
                n += sum(bool(c.get("verified")) for c in r["constructs"])
    return n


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
                  ("muted", f"({r['q1']}; {r['q2']}"),
                  ("muted", "Generic bias and heuristic terms and the named constructs of established bias "
                            "catalogues, each combined with decision-context terms")],
         "side": {"head": f"Records removed before screening (n = {c['dupes']:,})",
                  "body": ["Duplicates, automated deduplication within each search"]}},
        {"head": f"Records screened (n = {c['screened']:,})",
         "body": ["Title and abstract, explicit exclusion rules"],
         "side": {"head": f"Records excluded (n = {c['screen_excl']:,})",
                  "body": [f"{k} (n = {v:,})" for k, v in c["screen_reasons"]]}},
        {"head": f"Reports sought for extraction (n = {c['sought']:,})",
         "body": ["Title and abstract, full text where retrieved; named constructs extracted under a written "
                  "protocol, each name verified verbatim in the title or abstract"],
         "side": {"head": "Reports excluded or not assessed "
                          f"(n = {c['not_retrieved'] + c['not_assessed'] + c['elig_excl']:,})",
                  "body": [f"{k} (n = {v:,})" for k, v in c["elig_reasons"]]
                          + [f"Abstract not retrievable (n = {c['not_retrieved']:,})",
                             f"Other (n = {c['not_assessed']:,})"]}},
        {"head": f"Sources included (n = {c['included']:,})",
         "body": [f"With {c['mentions']:,} verified construct mentions",
                  ("muted", f"{c['inclusions'] - c['included']:,} sources retrieved by more than one search counted once")]},
        {"head": f"Taxonomy: {n_leaf} biases, {n_clusters} clusters, {n_families} families",
         "highlight": True,
         "side": {"kind": "note", "head": "Consolidation",
                  "body": ["Synonyms, sub-variants and umbrella terms merged; a construct retained when named in "
                           "two independent sources or documented in established catalogues"]}},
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
