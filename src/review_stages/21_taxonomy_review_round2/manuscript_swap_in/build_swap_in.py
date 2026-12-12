#!/usr/bin/env python3
"""Taxonomy v3 swap-in of the manuscript. HISTORICAL: applied on 12 Dec 2026.

Taxonomy v3 now is src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json (the
separate v3 file no longer exists) and src/analysis/visualizations_v2.py draws Figure S1 from
src/taxonomy_review/review_flow.py, so the analysis pipeline reproduces every swapped asset.
This script stops with a message when run now; it is kept as the record of the switch.

Regenerates every taxonomy-dependent figure and table for taxonomy v3 and writes
``main_taxonomy_v3.tex``, a copy of the current ``paper/report/main.tex`` with every
taxonomy-dependent passage rewritten. Shared code is imported, never edited: the taxonomy
path and the output folders are monkeypatched for the duration of this process.

    .venv/bin/python src/review_stages/21_taxonomy_review_round2/manuscript_swap_in/build_swap_in.py
        [--main PATH]      source manuscript (default: paper/report/main.tex)
        [--text-only]      skip the figures and tables (text and paths only)
        [--compile]        compile main_taxonomy_v3.tex with tectonic in this folder
        [--apply]          after a team decision only: write the v3 manuscript and assets into paper/
                           (originals backed up under backup/<timestamp>/)

The review is described and drawn as one systematic review. Every number written into the text
comes from the review outputs of the open-database searches
(src/review_stages/21_taxonomy_review_round2/outputs/), the v2 and v3 taxonomy files, or the
counts of the subscription-database searches and citation tracing fixed in
src/analysis/visualizations_v2.py (figSPRISMA_review_flow), which are read from that function's
source rather than copied. The two record sets are combined by summing (see combined_flow).

Each text rule matches a passage by pattern. When a passage is not found (main.tex is edited by
others), the build stops with the rule name and the section, so the pattern can be adapted. When
a rewritten passage differs from the text it was written against, a diff is printed as a warning,
because the rewrite would replace those edits.
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as _dt
import difflib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SRC = ROOT / "src"
ROUND2_OUT = HERE.parent / "outputs"
V2_PATH = ROOT / "src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json"
V3_PATH = ROOT / "src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant_v3.json"
PAPER_REPORT = ROOT / "paper/report"
PAPER_MAIN = PAPER_REPORT / "main.tex"
PAPER_ASSETS = ROOT / "paper/assets"
ANALYSIS_OUT = ROOT / "src/review_stages/analysis_outputs"

ASSETS = HERE / "assets"
FIGS = ASSETS / "figures"
TABS = ASSETS / "tables"
OUT_TEX = HERE / "main_taxonomy_v3.tex"

# Figures and tables whose content depends on the leaf list (checked in the paper):
#   fig1_taxonomy_tree     leaves, clusters and families drawn from the taxonomy
#   fig5_network           family node size and "(n = leaves)" label per family
#   figSPRISMA_review_flow review flow ending in the taxonomy counts (one combined flow here)
#   table1_taxonomy        clusters and leaves per family (Supplementary Table S1)
#   tableS6, tableS10      cluster and leaf inventories
SWAP_FIGURES = ["fig1_taxonomy_tree", "fig5_network", "figSPRISMA_review_flow"]
SWAP_TABLES = ["table1_taxonomy.tex", "tableS6_taxonomy_inventory.tex",
               "tableS10_taxonomy_leaf_inventory.tex"]

ROOT_KEY = "cognitive_biases_in_cyber_relevant_contexts"

# Review-flow canvas (inches), side-column width and font sizes. The figure is set at \textwidth
# (6.27 in); the saved canvas (about 6.3 in with the save margin) keeps the body text at or above
# 7 pt on the page, which build_review_flow checks, and the float fits below the Supplementary
# headings on their page.
FLOW_WIDTH = 6.1
FLOW_SIDE_W = 2.5
FLOW_FS_BODY = 7.2
FLOW_FS_HEAD = 7.7
TEXTWIDTH_IN = (210 - 2 * 25.4) / 25.4      # a4paper, margin=2.54cm (main.tex geometry)
MIN_EFFECTIVE_PT = 7.0

# Prose names of the families, in the register of the manuscript.
FAMILY_PROSE = {
    "attention_salience_and_signal_detection_biases":
        "attention, salience and signal-detection biases",
    "trust_source_credibility_and_truth_judgment_biases":
        "trust, source-credibility and truth-judgment biases",
    "evidence_search_hypothesis_testing_and_belief_updating_biases":
        "evidence search and belief-updating biases",
    "memory_familiarity_and_source_monitoring_biases":
        "memory, familiarity and source-monitoring biases",
    "risk_probability_uncertainty_and_outcome_valuation_biases":
        "risk, probability and outcome-valuation biases",
    "temporal_choice_default_action_and_commitment_biases":
        "temporal choice, default and commitment biases",
    "social_influence_authority_affiliation_and_identity_biases":
        "social influence, authority and identity biases",
    "self_assessment_attribution_and_metacognitive_biases":
        "self-assessment, attribution and metacognitive biases",
    "interface_choice_architecture_automation_and_warning_response_biases":
        "interface, automation and warning-response biases",
    "privacy_disclosure_and_self_presentation_biases":
        "privacy, disclosure and self-presentation biases",
    "affective_evaluation_and_mood_congruent_judgment_biases":
        "affective evaluation and mood-congruent judgment biases",
}

# Query-grid context ids of the open-database searches (query_grid.csv) and their prose names.
CONTEXT_PROSE = {
    "phishing": "phishing",
    "social_engineering": "social engineering",
    "cybersecurity_behaviour": "security behavior",
    "security_compliance": "security compliance",
    "authentication": "authentication",
    "warnings_alerts": "security warnings and alerts",
    "privacy_disclosure": "privacy disclosure",
    "misinformation_deception": "misinformation and deception",
    "scams_fraud": "scams and fraud",
    "human_automation_trust": "human-automation trust",
}

DATABASE_PROSE = {"openalex": "OpenAlex", "semanticscholar": "Semantic Scholar",
                  "crossref": "Crossref", "europepmc": "Europe PMC"}

# One review, one flow: the exclusion reasons logged for the subscription-database records
# (keys "R:<label>", from figSPRISMA_review_flow) and for the open-database records (rule codes
# S1-S7 and E2-E4, from prisma_counts.json) are merged into one set of categories. Every logged
# reason must map to exactly one category; the counts are summed, never edited.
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
    ("No cyber or online decision context",
     ["R:No cyber-relevant decision function", "E3"]),
    ("Ungrounded or ambiguous construct",
     ["R:Insufficient mechanistic grounding", "R:Ambiguous construct boundary"]),
]

# The search is described by its databases and search strings only: no term grid, no term or
# context counts. Checked in the figure text and in the whole of main_taxonomy_v3.tex.
FORBIDDEN_TERMS = [r"query[- ]grid", r"(?<![\d.,])388(?![\d]|[.,]\d)", r"\u00d7\s*10\b",
                   r"\\times\s*10\b"]
# "query grid" is checked in the taxonomy sections only, because the separate meta-analytic
# search (Supplementary Methods S1) is described by its own query grid; "388" and "x 10" are
# checked in the whole manuscript.
WHOLE_DOCUMENT_TERMS = FORBIDDEN_TERMS[1:]

# Parts of the manuscript that describe the taxonomy review (FORBIDDEN_TERMS apply there).
_FIG = (r"\\begin\{figure\}(?:(?!\\end\{figure\}).)*?\\label\{%s\}"
        r"(?:(?!\\end\{figure\}).)*\\end\{figure\}")
TAXONOMY_REGIONS = [
    ("Methods, Taxonomy Construction", r"\\subsection\{Taxonomy Construction\}.*?(?=\\subsection\{)"),
    ("Results, Taxonomy Structure", r"\\subsection\{Taxonomy Structure\}.*?(?=\\subsection\{)"),
    ("Figure 1", _FIG % "fig:taxonomy"),
    ("Figure S1", _FIG % "fig:s1"),
]

# Words that would present the review as sequential rounds; inserted text must not contain them.
SEQUENCE_WORDS = [r"\bround", r"first[- ]set", r"second[- ]set", r"second search", r"\bexpanded\b",
                  r"added later", r"\bupdated\b", r"previous version", r"\brevised\b",
                  r"\bsupplementary search", r"\bextended\b"]

NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
                7: "seven", 8: "eight", 9: "nine", 10: "ten"}


class SwapInError(RuntimeError):
    """A passage, file or count the swap-in depends on was not found or does not add up."""


def words(n: int) -> str:
    """APA: numbers below 10 in words (10 kept for 'ten contexts')."""
    return NUMBER_WORDS.get(n, f"{n:,}")


def say(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr, flush=True)


# ════════════════════════════════════════════════════════════════════════════
# Shared code, imported with patched paths
# ════════════════════════════════════════════════════════════════════════════

def import_shared():
    """Import the analysis modules with the taxonomy path pointing at v3."""
    sys.path.insert(0, str(SRC))
    import analysis.data_loader as dl
    dl.TAXONOMY_PATH = V3_PATH
    import analysis.visualizations_v2 as viz
    viz.FIG_DIR = FIGS
    return dl, viz


# ════════════════════════════════════════════════════════════════════════════
# Facts: every number used below
# ════════════════════════════════════════════════════════════════════════════

def _read_json(path: Path) -> dict:
    if not path.exists():
        raise SwapInError(f"missing input file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _taxonomy_counts(path: Path) -> dict:
    root = _read_json(path)[ROOT_KEY]
    fam = {f: sum(len(leaves) for leaves in cl.values()) for f, cl in root.items()}
    return {"leaves": sum(fam.values()), "clusters": sum(len(cl) for cl in root.values()),
            "families": len(root), "per_family": fam}


def round1_counts(viz) -> dict:
    """Round-1 counts, read from the source of figSPRISMA_review_flow (the only record)."""
    src = textwrap.dedent(inspect.getsource(viz.figSPRISMA_review_flow))
    vals: dict = {}
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            pairs = []
            if isinstance(tgt, ast.Name):
                pairs = [(tgt, node.value)]
            elif isinstance(tgt, ast.Tuple) and isinstance(node.value, ast.Tuple):
                pairs = list(zip(tgt.elts, node.value.elts))
            for t, v in pairs:
                if isinstance(t, ast.Name):
                    try:
                        vals[t.id] = ast.literal_eval(v)
                    except (ValueError, TypeError, SyntaxError):
                        pass
    need = ["n_db", "n_cite", "n_after_dedup", "ta_excl", "n_fulltext", "ft_excl", "n_sources",
            "q1", "q2"]
    missing = [k for k in need if k not in vals]
    if missing:
        raise SwapInError("subscription-database counts not found in visualizations_v2.figSPRISMA_review_flow "
                          f"(missing {missing}); update round1_counts() in build_swap_in.py")
    vals["n_dupes"] = vals["n_db"] + vals["n_cite"] - vals["n_after_dedup"]
    vals["n_ta_excl"] = sum(v for _, v in vals["ta_excl"])
    vals["n_ft_excl"] = sum(v for _, v in vals["ft_excl"])
    if vals["n_after_dedup"] - vals["n_ta_excl"] != vals["n_fulltext"]:
        raise SwapInError("subscription-database screening counts do not add up")
    if vals["n_fulltext"] - vals["n_ft_excl"] != vals["n_sources"]:
        raise SwapInError("subscription-database eligibility counts do not add up")
    return vals


def load_facts(viz) -> dict:
    p = _read_json(ROUND2_OUT / "prisma_counts.json")
    meta = _read_json(ROUND2_OUT / "run_metadata.json")
    ev = _read_json(ROUND2_OUT / "family_structure_evidence.json")
    v2, v3 = _taxonomy_counts(V2_PATH), _taxonomy_counts(V3_PATH)
    r1 = round1_counts(viz)

    with open(ROUND2_OUT / "consolidation_table.csv", newline="", encoding="utf-8") as fh:
        cons = list(csv.DictReader(fh))
    added = [r for r in cons if r["change"] == "added"]
    merged = [r for r in cons if r["change"] == "merged_into"]
    new_clusters = [r for r in cons if r["change"] == "cluster_added"]

    with open(ROUND2_OUT / "query_grid_terms.csv", newline="", encoding="utf-8") as fh:
        terms = list(csv.DictReader(fh))
    term_n = {k: sum(1 for t in terms if t["source"] == k) for k in ("generic", "leaf", "catalogue")}
    with open(ROUND2_OUT / "query_grid.csv", newline="", encoding="utf-8") as fh:
        contexts = sorted({r["context"] for r in csv.DictReader(fh)} - {"all_contexts"})
    unknown = [c for c in contexts if c not in CONTEXT_PROSE]
    if unknown:
        raise SwapInError(f"query-grid contexts without a prose name: {unknown} (CONTEXT_PROSE)")

    ident = p["identification"]
    scr = p["screening_title_abstract"]
    ret = p["retrieval"]
    elig = p["eligibility_abstract_level"]
    inc = p["included"]
    con = p["consolidation"]

    # Screening reasons, title-only variants folded into their rule.
    reasons: dict[str, int] = {}
    for k, v in scr["excluded_by_reason"].items():
        base = k.replace(" [title only]", "")
        reasons[base] = reasons.get(base, 0) + v

    # Leaf merges: "<removed leaf> into <kept leaf>".
    merges = []
    for r in merged:
        kept = r["construct_names"].split(";")[0].strip()
        merges.append((r["leaf"].replace("_", " "), kept.replace("_", " ")))

    supported = sum(f["leaves_with_round2_support"] for f in ev["families"].values())
    fam_sources = {f: d["sources"] for f, d in ev["families"].items()}

    f = {
        "r1": r1, "v2": v2, "v3": v3,
        "db_counts": ident["records_identified_by_database"],
        "identified": ident["records_identified_total"],
        "dupes": ident["duplicates_removed_across_databases"],
        "screened": scr["records_screened"],
        "ta_excluded": scr["records_excluded"],
        "ta_reasons": reasons,
        "passed": scr["records_passed"],
        "sought": ret["reports_sought_abstract_level"],
        "not_retrieved": ret["reports_not_retrieved"],
        "not_assessed": ret["reports_not_assessed"],
        "not_assessed_tiers": sorted(int(k) for k in ret["not_assessed_by_screening_tier"]),
        "assessed": elig["reports_assessed"],
        "el_excluded": elig["reports_excluded"],
        "el_reasons": elig["excluded_by_reason"],
        "included": inc["sources_included_abstract_level"],
        "included_fulltext": inc["sources_included_full_text_level"],
        "mentions": inc["verified_construct_mentions_in_included_sources"],
        "candidates_2plus": con["distinct_candidates_2plus_independent"],
        "n_added": len(added), "n_merged": len(merged), "n_new_clusters": len(new_clusters),
        "new_clusters": [r["cluster"].replace("_", " ") for r in new_clusters],
        "merges": merges,
        "term_n": term_n, "contexts": contexts,
        "model": meta["llm"]["model"], "temperature": meta["llm"]["temperature"],
        "supported": supported, "mapped_sources": ev["mapped_sources"],
        "fam_sources": fam_sources,
    }

    # ── consistency checks: the text must never state numbers that disagree ──
    checks = [
        (f["identified"] == sum(f["db_counts"].values()), "identified = sum over databases"),
        (f["identified"] - f["dupes"] == f["screened"], "identified - duplicates = screened"),
        (f["screened"] == f["ta_excluded"] + f["passed"], "screened = excluded + passed"),
        (sum(reasons.values()) == f["ta_excluded"], "screening reasons sum to excluded"),
        (f["passed"] == f["sought"], "passed = sought"),
        (f["sought"] == f["not_retrieved"] + f["not_assessed"] + f["assessed"],
         "sought = not retrieved + not assessed + assessed"),
        (f["assessed"] == f["el_excluded"] + f["included"], "assessed = excluded + included"),
        (sum(f["el_reasons"].values()) == f["el_excluded"], "eligibility reasons sum to excluded"),
        (f["included_fulltext"] == 0, "open-database records are abstract-level only"),
        ((v2["leaves"], v2["clusters"], v2["families"]) ==
         (p["taxonomy"]["v2"]["leaves"], p["taxonomy"]["v2"]["clusters"], p["taxonomy"]["v2"]["families"]),
         "v2 JSON matches prisma_counts.json"),
        ((v3["leaves"], v3["clusters"], v3["families"]) ==
         (p["taxonomy"]["v3"]["leaves"], p["taxonomy"]["v3"]["clusters"], p["taxonomy"]["v3"]["families"]),
         "v3 JSON matches prisma_counts.json"),
        (v2["leaves"] + f["n_added"] - f["n_merged"] == v3["leaves"], "v2 + added - merged = v3 leaves"),
        (v2["clusters"] + f["n_new_clusters"] == v3["clusters"], "v2 + new clusters = v3 clusters"),
        (v2["families"] == v3["families"] and set(v2["per_family"]) == set(v3["per_family"]),
         "families unchanged"),
        (set(v3["per_family"]) == set(FAMILY_PROSE), "every family has a prose name"),
        (term_n["leaf"] == v2["leaves"], "query grid holds every v2 leaf"),
        (sum(d["leaves_v3"] for d in ev["families"].values()) == v3["leaves"],
         "family evidence covers every v3 leaf"),
        (len(f["contexts"]) == 10, "ten query contexts"),
    ]
    failed = [name for ok, name in checks if not ok]
    if failed:
        raise SwapInError("review counts do not add up: " + "; ".join(failed))
    f["flow"] = combined_flow(f)
    return f


# ════════════════════════════════════════════════════════════════════════════
# Figures and tables
# ════════════════════════════════════════════════════════════════════════════

def build_fig1(viz, dl) -> None:
    _, tax = dl.load_taxonomy()
    viz.fig1_taxonomy_tree(tax)


def build_fig5(viz, dl) -> None:
    """Figure 5 with v3 family sizes; matrix inputs as written by the analysis pipeline."""
    import pandas as pd
    _, tax = dl.load_taxonomy()
    ecbss = pd.read_csv(ANALYSIS_OUT / "ecbss_direct.csv", index_col="emotion")
    labels = pd.read_csv(ANALYSIS_OUT / "emotion_cluster_labels.csv").set_index("emotion")["emotion_cluster"]
    cluster_ecbss = pd.read_csv(ANALYSIS_OUT / "cluster_ecbss.csv", index_col="emotion_cluster")
    cluster_ecbss.index = cluster_ecbss.index.astype(int)
    labels = labels.astype(int)
    ecbss = ecbss.loc[ecbss.index.intersection(labels.index)]
    viz.fig5_network(cluster_ecbss, labels, tax, ecbss)


def combined_flow(f: dict) -> dict:
    """Counts of the single review flow over every record set, with checked sums.

    The records of the PsycINFO, Web of Science, ACM Digital Library and IEEE Xplore searches
    and of citation tracing are not archived at record level (only their counts, kept in
    figSPRISMA_review_flow), so they cannot be matched against the open-database records by DOI
    or title. Counts are therefore summed, and the duplicates are those removed within each of
    the two record sets.
    """
    r1 = f["r1"]
    screen_logged = {f"R:{k}": v for k, v in r1["ta_excl"]}
    screen_logged.update({k.split()[0]: v for k, v in f["ta_reasons"].items()})
    elig_logged = {f"R:{k}": v for k, v in r1["ft_excl"]}
    elig_logged.update({k.split()[0]: v for k, v in f["el_reasons"].items()})

    def merge(logged: dict, categories: list, what: str) -> list:
        used = [k for _, keys in categories for k in keys]
        twice = sorted({k for k in used if used.count(k) > 1})
        unmapped = sorted(set(logged) - set(used))
        unknown = sorted(set(used) - set(logged))
        if twice or unmapped or unknown:
            raise SwapInError(f"{what} categories do not cover the logged reasons exactly "
                              f"(mapped twice {twice}, unmapped {unmapped}, not logged {unknown})")
        merged = [(label, sum(logged[k] for k in keys)) for label, keys in categories]
        return sorted(merged, key=lambda kv: -kv[1])

    c = {
        "db_sub": r1["n_db"], "cite": r1["n_cite"],
        "db_open": dict(sorted(f["db_counts"].items(), key=lambda kv: -kv[1])),
        "identified": r1["n_db"] + r1["n_cite"] + f["identified"],
        "dupes": r1["n_dupes"] + f["dupes"],
        "screened": r1["n_after_dedup"] + f["screened"],
        "screen_excl": r1["n_ta_excl"] + f["ta_excluded"],
        "screen_reasons": merge(screen_logged, SCREEN_CATEGORIES, "screening"),
        "sought_full": r1["n_fulltext"], "sought_abs": f["sought"],
        "sought": r1["n_fulltext"] + f["sought"],
        "not_retrieved": f["not_retrieved"], "not_assessed": f["not_assessed"],
        "assessed_full": r1["n_fulltext"], "assessed_abs": f["assessed"],
        "assessed": r1["n_fulltext"] + f["assessed"],
        "elig_excl": r1["n_ft_excl"] + f["el_excluded"],
        "elig_reasons": merge(elig_logged, ELIGIBILITY_CATEGORIES, "eligibility"),
        "included_full": r1["n_sources"], "included_abs": f["included"],
        "included": r1["n_sources"] + f["included"],
    }
    checks = [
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
        raise SwapInError("combined review counts do not add up: " + "; ".join(failed))
    return c


def nb(text: str) -> str:
    """Keep multi-word database names on one line in the flow diagram."""
    for name in ("Web of Science", "ACM Digital Library", "IEEE Xplore", "Semantic Scholar",
                 "Europe PMC"):
        text = text.replace(name, name.replace(" ", "\u00a0"))
    return text


def build_review_flow(viz, f: dict) -> None:
    """Supplementary Figure S1: one PRISMA 2020 flow, drawn by the shared renderer."""
    c, r1, v3 = f["flow"], f["r1"], f["v3"]
    tn = f["term_n"]
    rows = [
        {"head": f"Records identified (n = {c['identified']:,})",
         "body": [nb(f"PsycINFO, Web of Science, ACM Digital Library and IEEE Xplore "
                     f"(n = {c['db_sub']:,})"),
                  "; ".join(nb(f"{DATABASE_PROSE[k]} (n = {v:,})") for k, v in c["db_open"].items()),
                  f"Citation tracing and reference lists (n = {c['cite']:,})",
                  ("gap",),
                  ("muted", f"({r1['q1']}; {r1['q2']}")],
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
         "body": [f"With {f['mentions']:,} verified construct mentions"]},
        {"head": f"Taxonomy: {v3['leaves']} leaf biases, {v3['clusters']} clusters, "
                 f"{v3['families']} families",
         "highlight": True,
         "side": {"kind": "note", "head": "Manual curation",
                  "body": ["Against the draft hierarchy; families held fixed"]}},
    ]
    for r in rows:
        blob = json.dumps(r, ensure_ascii=False)
        if any(re.search(w, blob, re.I) for w in SEQUENCE_WORDS):
            raise SwapInError(f"figure text presents the review as sequential: {r['head']}")
        if any(re.search(w, blob, re.I) for w in FORBIDDEN_TERMS):
            raise SwapInError(f"figure text describes the search by a term grid: {r['head']}")
    bands = [("Identification", 0, 0), ("Screening", 1, 3), ("Included", 4, 5)]
    with viz.plt.rc_context(viz._SANS_RC):
        viz._prisma_flow(rows, bands, "figSPRISMA_review_flow", width=FLOW_WIDTH,
                         side_w=FLOW_SIDE_W, fs_head=FLOW_FS_HEAD, fs_body=FLOW_FS_BODY)
    from PIL import Image
    with Image.open(FIGS / "figSPRISMA_review_flow.png") as im:
        width_in, height_in = im.size[0] / 300.0, im.size[1] / 300.0
    effective = FLOW_FS_BODY * TEXTWIDTH_IN / width_in
    if effective < MIN_EFFECTIVE_PT:
        raise SwapInError(f"Figure S1 body text would be {effective:.2f} pt on the page "
                          f"(minimum {MIN_EFFECTIVE_PT}); reduce FLOW_WIDTH or raise FLOW_FS_BODY")
    say(f"  Figure S1: {width_in:.2f} x {height_in:.2f} in canvas, "
        f"{height_in * TEXTWIDTH_IN / width_in:.2f} in tall at text width, body text {effective:.2f} pt")


def build_tables(dl) -> None:
    """The taxonomy tables of generate_tables.main(), written to assets/tables only."""
    import analysis.generate_tables as gt
    gt.TABLES = TABS
    original = gt.write_table

    def write_selected(name: str, content: str) -> None:
        if name in SWAP_TABLES:
            original(name, content)

    gt.write_table = write_selected
    try:
        gt.main()
    finally:
        gt.write_table = original
    missing = [t for t in SWAP_TABLES if not (TABS / t).exists()]
    if missing:
        raise SwapInError(f"tables not written: {missing}")


def build_assets(f: dict, viz, dl) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    TABS.mkdir(parents=True, exist_ok=True)
    say("[figures]")
    build_fig1(viz, dl)
    build_fig5(viz, dl)
    build_review_flow(viz, f)
    say("[tables]")
    build_tables(dl)


# ════════════════════════════════════════════════════════════════════════════
# Text
# ════════════════════════════════════════════════════════════════════════════

Repl = Union[str, Callable[[re.Match], str]]


@dataclass
class Rule:
    name: str                      # short id shown in errors
    where: str                     # section of the manuscript
    pattern: str
    repl: Repl
    count: int = 1                 # exact number of matches required (0: at least one)
    scope: Optional[str] = None    # region (must match once) the rule is confined to
    flags: int = re.S
    written_against: Optional[str] = None   # passage text this rewrite was written for


# Sentinels mark inserted text, so the residual check below ignores it.
_IN, _OUT = "\x02", "\x03"


def _mark(s: str) -> str:
    return f"{_IN}{s}{_OUT}"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace(_IN, "").replace(_OUT, "")).strip()


def _sentences(s: str) -> list[str]:
    return re.split(r"(?<=[.;])\s+", _norm(s))


def apply_rule(text: str, rule: Rule, log: list) -> str:
    a, b = 0, len(text)
    if rule.scope:
        scopes = list(re.finditer(rule.scope, text, re.S))
        if len(scopes) != 1:
            raise SwapInError(
                f"[{rule.name}] {rule.where}: the section that holds this passage was found "
                f"{len(scopes)} times (expected once). Scope pattern: {rule.scope!r}")
        a, b = scopes[0].span()
    region = text[a:b]
    matches = list(re.finditer(rule.pattern, region, rule.flags))
    n = len(matches)
    if (rule.count and n != rule.count) or (not rule.count and n == 0):
        raise SwapInError(
            f"[{rule.name}] {rule.where}: passage not found as expected "
            f"({n} match(es), expected {rule.count or 'at least 1'}). main.tex was probably "
            f"edited here; adapt the pattern of rule '{rule.name}' in build_swap_in.py.\n"
            f"  pattern: {rule.pattern!r}")
    if rule.written_against is not None and _norm(matches[0].group(0)) != _norm(rule.written_against):
        diff = "\n".join(difflib.unified_diff(
            _sentences(rule.written_against), _sentences(matches[0].group(0)),
            "written against", "current main.tex", lineterm=""))
        warn(f"[{rule.name}] {rule.where}: the passage changed since the v3 text was written; "
             f"the rewrite replaces these edits, so carry them into the rule if they matter:\n{diff}")
    for m in matches:
        line = text.count("\n", 0, a + m.start()) + 1
        log.append((rule.name, rule.where, line))

    def sub(m: re.Match) -> str:
        out = rule.repl(m) if callable(rule.repl) else m.expand(rule.repl)
        return _mark(out)

    new_region = re.sub(rule.pattern, sub, region, flags=rule.flags)
    return text[:a] + new_region + text[b:]


def build_rules(f: dict) -> list[Rule]:
    r1, v3, c = f["r1"], f["v3"], f["flow"]
    n_leaf, n_clu, n_fam = v3["leaves"], v3["clusters"], v3["families"]
    sizes = v3["per_family"]
    lo, hi = min(sizes.values()), max(sizes.values())
    lo_f = sorted(k for k, v in sizes.items() if v == lo)
    hi_f = sorted(k for k, v in sizes.items() if v == hi)
    lo_txt = "; ".join(FAMILY_PROSE[k] for k in lo_f)
    hi_txt = "; ".join(FAMILY_PROSE[k] for k in hi_f)
    src = f["fam_sources"]
    s_hi = max(src, key=src.get)
    s_lo = min(src, key=src.get)
    tn = f["term_n"]
    contexts = [CONTEXT_PROSE[k] for k in CONTEXT_PROSE if k in f["contexts"]]
    dbs = [DATABASE_PROSE[k] for k in c["db_open"]]
    scr = dict(c["screen_reasons"])
    elig = dict(c["elig_reasons"])
    scope_lbl, construct_lbl = SCREEN_CATEGORIES[0][0], SCREEN_CATEGORIES[1][0]
    nocon_lbl, nostudy_lbl = ELIGIBILITY_CATEGORIES[0][0], ELIGIBILITY_CATEGORIES[1][0]
    merges = "; ".join(f"{a} into {b}" for a, b in f["merges"])
    n_unsup = n_leaf - f["supported"]
    n_db_total = 4 + len(dbs)

    methods_review = (
        r"In the second phase, this draft was curated through a PRISMA-informed systematic review "
        r"\citep{page2021prisma} (Supplementary Figure~\ref{fig:s1}). Inclusion required either (a) "
        r"direct empirical documentation in cyber or security-adjacent literature, or (b) a "
        r"theoretically defensible structural mapping to a cyber-relevant decision function, "
        r"specifically: trust and source-credibility assessment, urgency and temporal-pressure "
        r"responses, information-search and evidence evaluation, privacy-disclosure and "
        r"self-presentation decisions, compliance and exception-management, or authority and "
        r"social-influence processing. Umbrella constructs, disputed synonyms, and ambiguous subtype "
        r"distinctions were resolved by explicit definitional review; only after consolidation were "
        r"concepts placed into the taxonomy."
        "\n\n"
        f"Records were identified in {words(n_db_total)} bibliographic databases and by citation "
        f"tracing. Concept-sensitive Boolean searches combining cognitive-bias and heuristic terms "
        f"with security, online and decision terms, spanning the cognitive psychology, behavioral "
        f"economics, social psychology, and cybersecurity literatures, were run in the subscription "
        f"databases PsycINFO, Web of Science, the ACM Digital Library, and IEEE Xplore "
        f"({c['db_sub']:,} records) and in the open databases {', '.join(dbs[:-1])}, and {dbs[-1]} "
        f"({sum(c['db_open'].values()):,} records); citation tracing yielded {c['cite']:,} further "
        r"records. The search strings are given in Supplementary Figure~\ref{fig:s1}. "
        f"After removal of {c['dupes']:,} duplicates (within the subscription-database and "
        f"within the open-database records), {c['screened']:,} records were screened on title and "
        f"abstract against explicit exclusion rules, applied as deterministic text rules to the "
        f"open-database records. Of these, {c['screen_excl']:,} were excluded, chiefly as outside the "
        f"review scope ({scr[scope_lbl]:,}) or naming no bias construct ({scr[construct_lbl]:,})."
        "\n\n"
        f"Eligibility was judged on the title and abstract, using the full text where it was "
        f"retrieved, for {c['assessed']:,} reports taken in order of screening priority "
        f"({c['not_retrieved']:,} records had no retrievable abstract, and {c['not_assessed']:,} of the "
        f"lowest priority were not assessed because the extraction budget was reached). Named bias "
        f"constructs were extracted from titles and abstracts with a language model "
        r"(\modelid{}, temperature " f"{f['temperature']}" r") and retained only if the construct name "
        f"appeared verbatim in the title or abstract. After {c['elig_excl']:,} exclusions, chiefly "
        f"reports in which no named bias construct could be verified ({elig[nocon_lbl]:,}) or that "
        f"reported no human judgment or decision study ({elig[nostudy_lbl]:,}), {c['included']:,} "
        f"sources were included, with {f['mentions']:,} verified construct mentions."
        "\n\n"
        f"Extracted concepts were curated manually against the draft hierarchy. Construct mentions "
        f"were mapped onto leaves by name and alias, with model-assisted "
        f"classification of unmatched names, and every candidate construct named in at least two "
        f"independent sources (without a shared author; {f['candidates_2plus']:,} candidates) was "
        f"reviewed. A construct entered the hierarchy as a leaf only if it was a recognised, named "
        f"construct that met the inclusion rule and was not a synonym, sub-variant or umbrella term of "
        f"another leaf; it was placed in the best-fitting family and cluster, and a cluster was formed "
        f"only when at least three leaves shared a mechanism that no other cluster covered. Leaves that "
        f"duplicated another construct were merged ({merges}). The final taxonomy contained "
        f"{n_leaf:,} cognitive biases organized into {n_clu} clusters and {n_fam} families "
        r"(Figure~\ref{fig:taxonomy}; Supplementary Tables~\ref{tab:s1-taxonomy} "
        r"and~\ref{tab:s6-taxonomy}). "
        f"Curation operated on clusters and leaves: the {n_fam} families, and the family descriptions "
        f"that define the scoring units of the elicitation, were held fixed."
    )

    results_sizes = (
        f"Family sizes ranged from {lo} cognitive biases ({lo_txt}) to {hi} ({hi_txt}), reflecting "
        f"the uneven density of security-relevant empirical literature across processing domains. "
        f"Of the {n_leaf:,} leaves, {f['supported']:,} were named, directly or through an alias, "
        f"synonym or sub-variant, in the title or abstract of at least one included source; the "
        f"remaining {n_unsup} rest on the structural-mapping criterion (b). This evidence was "
        f"uneven across families, from {src[s_hi]:,} sources for {FAMILY_PROSE[s_hi]} to "
        f"{src[s_lo]:,} for {FAMILY_PROSE[s_lo]}."
    )

    s1_caption = r"\caption{PRISMA-informed review flow for taxonomy curation}"
    s1_note = (
        r"\fignote{PRISMA 2020 flow of the systematic review that curated the \emph{taxonomy}: "
        r"retained records in the centre, reasons for removal on the right. Eligibility was judged on "
        r"the title and abstract, using the full text where it was retrieved, and a construct counted "
        r"only when its name appeared verbatim in the title or abstract. Duplicates were removed within "
        r"the records of the subscription databases (PsycINFO, Web of Science, ACM Digital Library, "
        r"IEEE Xplore) with citation tracing and within those of the open databases (OpenAlex, Semantic "
        r"Scholar, Crossref, Europe PMC); the two sets were not matched against each other, so the "
        r"totals may count a source retrieved by both. The meta-analytic search has its own evidence "
        r"flow (Section~\ref{sec:methods-meta}; "
        r"Supplementary Figure~\ref{fig:s-meta-prisma}).}"
    )

    fig_scope = (r"\\begin\{figure\}(?:(?!\\end\{figure\}).)*?\\label\{%s\}"
                 r"(?:(?!\\end\{figure\}).)*\\end\{figure\}")

    return [
        Rule("abstract-counts", "Abstract",
             r"taxonomy of \d[\d,]* biases in \d+ clusters and \d+ families",
             f"taxonomy of {n_leaf:,} biases in {n_clu} clusters and {n_fam} families",
             scope=r"\\textbf\{Abstract\}.*?\\end\{minipage\}"),
        Rule("methods-review", "Methods, Taxonomy Construction (second paragraph)",
             r"In the second phase, this draft was curated.*?(?=\n[ \t]*\n|\Z)",
             lambda m: methods_review,
             scope=r"\\subsection\{Taxonomy Construction\}.*?(?=\\subsection\{)",
             written_against=WRITTEN_AGAINST["methods-review"]),
        Rule("results-counts", "Results, Taxonomy Structure",
             r"The final taxonomy contained \d[\d,]* cognitive biases organized into \d+ clusters "
             r"and \d+ families",
             f"The final taxonomy contained {n_leaf:,} cognitive biases organized into {n_clu} clusters "
             f"and {n_fam} families",
             scope=r"\\subsection\{Taxonomy Structure\}.*?(?=\\begin\{figure\})"),
        Rule("results-family-sizes", "Results, Taxonomy Structure",
             r"Family sizes ranged from [^.]*\.", lambda m: results_sizes,
             scope=r"\\subsection\{Taxonomy Structure\}.*?(?=\\begin\{figure\})",
             written_against=WRITTEN_AGAINST["results-family-sizes"]),
        Rule("fig1-note", "Figure 1 note",
             r"(\d+)( families \([^)]*\), )(\d+)( mechanistic clusters \([^)]*\) and )(\d+)( leaf biases)",
             lambda m: f"{n_fam}{m.group(2)}{n_clu}{m.group(4)}{n_leaf:,}{m.group(6)}",
             scope=fig_scope % "fig:taxonomy"),
        Rule("limitations-range", "Discussion, Limitations (family-level aggregation)",
             r"aggregating \d+--\d+ biases per family",
             f"aggregating {lo}--{hi} biases per family"),
        Rule("future-leaf-scoring", "Discussion, Future Directions",
             r"leaf-level scoring across all \d[\d,]* biases",
             f"leaf-level scoring across all {n_leaf:,} biases"),
        Rule("supp-meta-lexicon", "Supplementary Methods S1 (meta-analytic screening lexicon)",
             r"(\d[\d,]*-term) construct lexicon built from the taxonomy leaves and their literature "
             r"synonyms",
             r"\1 lexicon of bias constructs and their literature synonyms"),
        Rule("s1-caption", "Supplementary Figure S1 caption",
             r"\\caption\{[^{}]*\}", lambda m: s1_caption, scope=fig_scope % "fig:s1"),
        Rule("s1-note", "Supplementary Figure S1 note",
             r"\\fignote\{.*\}(?=\s*\\end\{figure\})", lambda m: s1_note,
             scope=fig_scope % "fig:s1",
             written_against=WRITTEN_AGAINST["s1-note"]),
        Rule("s1-size", "Supplementary Figure S1 (full text width, so the flow text stays at 7 pt)",
             r"\\includegraphics\[[^\]]*\](?=\{[^}]*figSPRISMA_review_flow)",
             r"\\includegraphics[width=\\textwidth,height=0.82\\textheight,keepaspectratio]",
             scope=fig_scope % "fig:s1"),
        Rule("s1-placement", "Supplementary Figure S1 (below the headings if it fits, else its own page)",
             r"\\begin\{figure\}\[[^\]]*\]", r"\\begin{figure}[!htbp]",
             scope=fig_scope % "fig:s1"),
    ]


# Passages as they stood in main.tex when the v3 text was written (12 Dec 2026). Used only to
# warn when co-authors have edited a passage that the swap-in rewrites as a whole.
WRITTEN_AGAINST = {
    "methods-review": (
        r"In the second phase, this draft was curated through a PRISMA-informed systematic review "
        r"\citep{page2021prisma}. Records were identified through broad concept-sensitive searches "
        r"spanning cognitive psychology, behavioral economics, social psychology, and cybersecurity "
        r"literatures; screened at title/abstract and full-text stages; and adjudicated through explicit "
        r"inclusion/exclusion rules documented in the preregistration workflow (Supplementary "
        r"Figure~\ref{fig:s1}). Inclusion required either (a) direct empirical documentation in cyber or "
        r"security-adjacent literature, or (b) a theoretically defensible structural mapping to a "
        r"cyber-relevant decision function, specifically: trust and source-credibility assessment, urgency "
        r"and temporal-pressure responses, information-search and evidence evaluation, privacy-disclosure "
        r"and self-presentation decisions, compliance and exception-management, or authority and "
        r"social-influence processing. Umbrella constructs, disputed synonyms, and ambiguous subtype "
        r"distinctions were resolved by explicit definitional review; only after consolidation were "
        r"concepts placed into the taxonomy. The frozen taxonomy contained 200 cognitive biases organized "
        r"into 40 clusters and 11 families (Figure~\ref{fig:taxonomy}; Supplementary "
        r"Tables~\ref{tab:s1-taxonomy} and~\ref{tab:s6-taxonomy})."),
    "results-family-sizes": (
        "Family sizes ranged from 6 cognitive biases (privacy, disclosure and self-presentation biases) "
        "to 38 (evidence search and belief-updating biases), reflecting the uneven density of "
        "security-relevant empirical literature across processing domains."),
    "s1-note": (
        r"\fignote{Top-down schematic of the preregistered review pipeline used to curate and freeze the "
        r"\emph{taxonomy}. The flow maps identification, screening, eligibility adjudication, and final "
        r"inclusion logic used before taxonomy output freeze. This review is distinct from the "
        r"meta-analytic search reported in Section~\ref{sec:methods-meta}, whose own evidence flow appears "
        r"in Supplementary Figure~\ref{fig:s-meta-prisma}.}"),
}

# Taxonomy statements of the v2 inventory that must not survive outside the rewritten
# passages. A hit means a new taxonomy-dependent passage was added to main.tex: add a rule.
RESIDUAL_PATTERNS = [
    r"\b200\s+(?:cognitive\s+|leaf\s+|leaf-level\s+)?bias",
    r"\b200\s+leaves",
    r"\b40\s+(?:mechanistic\s+|bias\s+)?clusters",
    r"\b716\b",
    r"\b127\s+(?:included\s+)?sources",
    r"\bfrom\s+6\s+cognitive\s+biases",
    r"\b38\s+\(evidence",
    r"\b12--25\b",
    r"\b6\s+in\s+Privacy",
    r"\b38\s+in\s+Evidence",
]


def residual_check(text: str) -> None:
    outside, depth = [], 0
    for ch in text:
        if ch == _IN:
            depth += 1
        elif ch == _OUT:
            depth -= 1
        outside.append(ch if depth == 0 else " ")
    plain = "".join(outside)
    hits = []
    for pat in RESIDUAL_PATTERNS:
        for m in re.finditer(pat, plain):
            line = plain.count("\n", 0, m.start()) + 1
            ctx = re.sub(r"\s+", " ", plain[max(0, m.start() - 60):m.end() + 60])
            hits.append(f"  line {line} of the rewritten text: ...{ctx}...")
    if hits:
        raise SwapInError("statements of the v2 taxonomy or review counts remain outside the rewritten "
                          "passages (add a rule for each):\n" + "\n".join(hits))


def remap_paths(text: str, mode: str) -> str:
    """Point the swapped assets to assets/ and every other asset to paper/assets (mode 'swapin')."""
    pat = re.compile(r"\.\./assets/(figures|tables)/([A-Za-z0-9_.\-]+)")
    local = {f"{n}.pdf" for n in SWAP_FIGURES} | set(SWAP_TABLES)
    found = {m.group(2) for m in pat.finditer(text)}
    missing = sorted(local - found)
    if missing:
        raise SwapInError(f"main.tex no longer references these taxonomy assets: {missing}; "
                          "check the figure and table environments")
    if mode == "paper":
        return text
    to_paper = Path(os.path.relpath(PAPER_ASSETS, HERE)).as_posix()

    def sub(m: re.Match) -> str:
        kind, name = m.group(1), m.group(2)
        return f"assets/{kind}/{name}" if name in local else f"{to_paper}/{kind}/{name}"

    return pat.sub(sub, text)


def copy_bibliography(text: str) -> None:
    for m in re.finditer(r"\\bibliography\{([^}]*)\}", text):
        for name in m.group(1).split(","):
            name = name.strip()
            srcf = PAPER_REPORT / f"{name}.bib"
            if not srcf.exists():
                raise SwapInError(f"bibliography file not found: {srcf}")
            dst = HERE / f"{name}.bib"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(srcf, dst)


def build_text(f: dict, source: Path, mode: str) -> tuple[str, list]:
    text = source.read_text(encoding="utf-8")
    if "Extracted concepts were curated manually against the draft hierarchy" in text:
        raise SwapInError(f"{source} already holds the v3 taxonomy text; nothing to swap in")
    log: list = []
    for rule in build_rules(f):
        text = apply_rule(text, rule, log)
    residual_check(text)
    inserted = re.findall(f"{_IN}(.*?){_OUT}", text, re.S)
    if any("\u2014" in s or "---" in s for s in inserted):
        raise SwapInError("a rewritten passage contains an em dash")
    seq = sorted({m.group(0) for seg in inserted for w in SEQUENCE_WORDS
                  for m in re.finditer(w, seg, re.I)})
    if seq:
        raise SwapInError(f"a rewritten passage presents the review as sequential: {seq}")
    text = text.replace(_IN, "").replace(_OUT, "")
    # The review search is described by databases and search strings only. Checked in every
    # rewritten passage and in the taxonomy sections and floats as they stand in the output.
    # (The meta-analytic benchmark in Supplementary Methods S1 has its own, separate search.)
    regions = [("rewritten passage", seg, FORBIDDEN_TERMS) for seg in inserted]
    for name, pat in TAXONOMY_REGIONS:
        regions += [(name, m.group(0), FORBIDDEN_TERMS) for m in re.finditer(pat, text, re.S)]
    regions.append(("manuscript", text, WHOLE_DOCUMENT_TERMS))
    hits = []
    for name, seg, terms in regions:
        for w in terms:
            for m in re.finditer(w, seg, re.I):
                ctx = re.sub(r"\s+", " ", seg[max(0, m.start() - 50):m.end() + 50])
                hits.append(f"  {name}: ...{ctx}...")
    if hits:
        raise SwapInError("the taxonomy review is described by a term grid (not allowed: "
                          "'query grid', '388', 'x 10'):\n" + "\n".join(sorted(set(hits))))
    text = remap_paths(text, mode)
    return text, log


# ════════════════════════════════════════════════════════════════════════════
# Compile and apply
# ════════════════════════════════════════════════════════════════════════════

def compile_pdf() -> None:
    exe = shutil.which("tectonic")
    if not exe:
        raise SwapInError("tectonic not found on PATH")
    say("[compile] tectonic --reruns 4 main_taxonomy_v3.tex")
    res = subprocess.run([exe, "--reruns", "4", OUT_TEX.name], cwd=HERE,
                         capture_output=True, text=True)
    out = res.stdout + res.stderr
    (HERE / "main_taxonomy_v3.compile.log").write_text(out, encoding="utf-8")
    keep = sorted({l.strip() for l in out.splitlines()
                   if re.search(r"error|undefined|Overfull|multiply|too large", l, re.I)})
    for line in keep[:40]:
        say("  " + line)
    pdf = HERE / "main_taxonomy_v3.pdf"
    if shutil.which("pdfinfo") and pdf.exists():
        pages = re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                                                            text=True).stdout)
        if pages:
            say(f"  {pages.group(1)} pages")
    if res.returncode != 0:
        raise SwapInError("tectonic failed; see main_taxonomy_v3.compile.log")
    say(f"  wrote {HERE / 'main_taxonomy_v3.pdf'}")


def apply_to_paper(f: dict, source: Path) -> None:
    """Write the v3 manuscript and the swapped assets into paper/ (after the team's decision)."""
    text, _ = build_text(f, source, mode="paper")      # stops before any write if a rule fails
    missing = [p for p in [FIGS / f"{n}.{e}" for n in SWAP_FIGURES for e in ("pdf", "png")]
               + [TABS / t for t in SWAP_TABLES] if not p.exists()]
    if missing:
        raise SwapInError(f"swap-in assets missing: {missing}")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = HERE / "backup" / stamp
    (backup / "figures").mkdir(parents=True, exist_ok=True)
    (backup / "tables").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PAPER_MAIN, backup / "main.tex")
    for n in SWAP_FIGURES:
        for ext in ("pdf", "png"):
            dst = PAPER_ASSETS / "figures" / f"{n}.{ext}"
            if dst.exists():
                shutil.copy2(dst, backup / "figures" / dst.name)
            shutil.copy2(FIGS / f"{n}.{ext}", dst)
    for t in SWAP_TABLES:
        dst = PAPER_ASSETS / "tables" / t
        if dst.exists():
            shutil.copy2(dst, backup / "tables" / t)
        shutil.copy2(TABS / t, dst)
    PAPER_MAIN.write_text(text, encoding="utf-8")
    say(f"[apply] wrote {PAPER_MAIN} and {len(SWAP_FIGURES)} figures, {len(SWAP_TABLES)} tables "
        f"into paper/assets; originals in {backup}")
    say("[apply] next: point TAXONOMY_PATH (src/analysis/data_loader.py) to the v3 file and port "
        "the combined review flow into figSPRISMA_review_flow (README), or the next pipeline run "
        "redraws Figures 1, 5 and S1 and the taxonomy tables from v2")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--main", type=Path, default=PAPER_MAIN, help="source manuscript")
    ap.add_argument("--text-only", action="store_true", help="skip figures and tables")
    ap.add_argument("--compile", action="store_true", help="compile with tectonic")
    ap.add_argument("--apply", action="store_true",
                    help="write the v3 manuscript and assets into paper/ (team decision required)")
    args = ap.parse_args()
    if not V3_PATH.exists():
        raise SwapInError("historical: taxonomy v3 was adopted on 12 Dec 2026 and replaced the "
                          "taxonomy file; the pipeline (run_pipeline.py) now reproduces every asset "
                          "this script built. See README.md in this folder.")
    if args.apply and args.text_only:
        ap.error("--apply needs freshly built assets; run it without --text-only")

    dl, viz = import_shared()
    f = load_facts(viz)
    say(f"taxonomy v3: {f['v3']['leaves']} leaves, {f['v3']['clusters']} clusters, "
        f"{f['v3']['families']} families; review: {f['flow']['identified']:,} identified, "
        f"{f['flow']['included']:,} included")
    if not args.text_only:
        build_assets(f, viz, dl)
    text, log = build_text(f, args.main.resolve(), mode="swapin")
    OUT_TEX.write_text(text, encoding="utf-8")
    copy_bibliography(text)
    say(f"[text] wrote {OUT_TEX} from {args.main}")
    for name, where, line in log:
        say(f"  {name:<22} line {line:>4}  {where}")
    if args.compile:
        compile_pdf()
    if args.apply:
        apply_to_paper(f, args.main.resolve())


if __name__ == "__main__":
    try:
        main()
    except SwapInError as exc:
        print(f"\nSWAP-IN STOPPED: {exc}", file=sys.stderr)
        sys.exit(2)
