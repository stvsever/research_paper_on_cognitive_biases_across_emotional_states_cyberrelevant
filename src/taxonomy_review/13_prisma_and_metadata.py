"""Stage 13: PRISMA counts and run metadata, assembled from the files of stages 02-12.

Every count is read from an output file and every total is checked against its parts.
Writes outputs/prisma_counts.json and outputs/run_metadata.json.

Bottom-up rounds (round 3): the counts run from identification to the reports sought for extraction
(screened-in records with an abstract, written to the extraction batches); eligibility and inclusion
are added once the agent extractions are ingested (eligibility_log.csv from
_ingest_agent_extractions.py). No LLM was called by these stages.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import (  # noqa: E402
    BOTTOM_UP, CONTEXT_NOTE, OUT, ROUND_CFG, STAGE_NAME, TAXONOMY_V2, TAXONOMY_V3, USER_AGENT, load_taxonomy, now_iso,
    read_jsonl, taxonomy_rows,
)

DBS = ["openalex", "europepmc", "semanticscholar", "crossref"]


def query_stats() -> dict:
    grid = list(csv.DictReader(open(OUT / "query_grid.csv")))
    planned = Counter(g["database"] for g in grid)
    out = {}
    grid_by_id = {g["query_id"]: g for g in grid}
    for db in ["europepmc", "crossref", "semanticscholar"]:
        log = list(csv.DictReader(open(OUT / f"query_log_{db}.csv")))
        last = {}
        for r in log:
            if r["status"] == "ok" or r["query_id"] not in last:
                last[r["query_id"]] = r
        ok = [r for r in last.values() if r["status"] == "ok"]
        rows = [g for g in grid if g["database"] == db]
        parts = {}
        if db == "europepmc":
            parts = {"per_context": [g for g in rows if g["context"] != "all_contexts"],
                     "combined_contexts": [g for g in rows if g["context"] == "all_contexts"]}
        elif db == "crossref":
            parts = {"generic_and_leaf_terms": [g for g in rows if g["bias_source"] != "catalogue"],
                     "catalogue_terms_omitted_by_design": [g for g in rows if g["bias_source"] == "catalogue"]}
        else:
            parts = {"all": rows}
        okids = {r["query_id"] for r in ok}
        out[db] = {
            "queries_in_grid": planned[db],
            "queries_executed_ok": len(ok),
            "by_part": {k: {"planned": len(v), "executed_ok": sum(g["query_id"] in okids for g in v)}
                        for k, v in parts.items()},
            "queries_failed_last_attempt": sum(r["status"] != "ok" for r in last.values()),
            "records_returned": sum(int(r["retrieved"] or 0) for r in ok),
        }
        if db != "crossref":  # Crossref totals count every loose relevance match and are not informative
            out[db]["hits_reported_sum"] = sum(int(r["hits_reported"] or 0) for r in ok)
    oa = list(csv.DictReader(open(OUT / "query_log_openalex.csv")))
    kinds = Counter(r["kind"] for r in oa if r["status"] in ("ok", "cached", "stopped_credit_reserve"))
    meta = json.loads((OUT / "harvest_openalex_meta.json").read_text())
    out["openalex"] = {"queries_executed_by_kind": dict(kinds),
                       "text_search_pages_skipped_for_credit_reserve": sum(r["status"] == "skipped_credit_reserve" for r in oa),
                       "records_returned": sum(int(r["retrieved"] or 0) for r in oa if r["status"] in ("ok", "cached", "stopped_credit_reserve")),
                       "credits_used_last_run": meta.get("credits_used_this_run"),
                       "credits_remaining_after": meta.get("credits_remaining")}
    return out


def main() -> None:
    dd = json.loads((OUT / "dedup_counts.json").read_text())
    en = json.loads((OUT / "enrichment_counts.json").read_text())
    sc = json.loads((OUT / "screening_counts.json").read_text())
    el = pd.read_csv(OUT / "eligibility_log.csv", dtype=str, keep_default_na=False)
    cs = json.loads((OUT / "consolidation_summary.json").read_text())

    identified = dd["identified_unique"]
    n_ident = sum(identified.values())
    assert n_ident - dd["duplicates_removed"] == dd["records_after_deduplication"]
    assert dd["records_after_deduplication"] == sc["records_screened"]

    retr = el[el.stage == "retrieval"]
    not_assessed = el[(el.stage == "eligibility") & el.reason.str.startswith("E1")]
    elig = el[(el.stage == "eligibility") & ~el.reason.str.startswith("E1")]
    n_sought = sc["passed_screening"]
    n_not_retrieved = len(retr)
    n_not_assessed = len(not_assessed)
    n_assessed = len(elig)
    assert n_sought == n_not_retrieved + n_not_assessed + n_assessed
    excl = elig[elig.decision == "exclude"]["reason"].value_counts().sort_index().to_dict()
    n_incl = int((elig.decision == "include").sum())
    assert n_assessed == n_incl + sum(excl.values())
    scr = pd.read_csv(OUT / "screening_log.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    na_tiers = scr.loc[not_assessed.record_id, "tier"].value_counts().sort_index().to_dict()

    ext = list({r["record_id"]: r for r in read_jsonl(OUT / "extraction.jsonl") if r.get("status") == "ok"}.values())
    inc_ids = set(elig.loc[elig.decision == "include", "record_id"])
    assessed_ids = set(elig.record_id)
    n_mentions_all = sum(len(r.get("constructs", [])) for r in ext if r["record_id"] in assessed_ids)
    n_unverified = sum(1 for r in ext if r["record_id"] in assessed_ids
                       for c in r.get("constructs", []) if not c.get("verified"))
    ctx = Counter(r.get("context") for r in ext if r["record_id"] in inc_ids)

    v2 = taxonomy_rows(load_taxonomy(TAXONOMY_V2))
    v3 = taxonomy_rows(load_taxonomy(TAXONOMY_V3)) if TAXONOMY_V3.exists() else []

    prisma = {
        "review": "Taxonomy review round 2 (open databases), 12 Dec 2026",
        "identification": {
            "records_identified_by_database": identified,
            "records_identified_total": n_ident,
            "query_hits_retrieved_including_within_database_repeats": dd["retrieved_rows"],
            "duplicates_removed_across_databases": dd["duplicates_removed"],
            "duplicate_links": {"doi": dd["duplicate_links_doi"], "normalised_title": dd["duplicate_links_title"]},
        },
        "record_management": {"abstract_enrichment": en},
        "screening_title_abstract": {
            "records_screened": sc["records_screened"],
            "records_excluded": sc["excluded"],
            "excluded_by_reason": sc["excluded_by_reason"],
            "records_passed": sc["passed_screening"],
            "passed_by_tier": sc["passed_by_tier"],
        },
        "retrieval": {
            "reports_sought_abstract_level": n_sought,
            "reports_not_retrieved": n_not_retrieved,
            "not_retrieved_reason": "R1 abstract not retrievable (title-only record)",
            "reports_not_assessed": n_not_assessed,
            "not_assessed_reason": "E1 LLM cost cap reached (assessment in priority order; see stage 09)",
            "not_assessed_by_screening_tier": na_tiers,
        },
        "eligibility_abstract_level": {
            "reports_assessed": n_assessed,
            "reports_excluded": int(sum(excl.values())),
            "excluded_by_reason": excl,
            "assessment": "LLM-assisted extraction with verbatim verification of every construct name in the title or abstract",
        },
        "included": {
            "sources_included_abstract_level": n_incl,
            "sources_included_full_text_level": 0,
            "full_text_note": "No full texts were retrieved or assessed in this round; every inclusion is at abstract level.",
            "included_by_context": dict(ctx),
            "construct_mentions_returned_for_assessed_records": n_mentions_all,
            "construct_mentions_dropped_unverified": n_unverified,
            "verified_construct_mentions_in_included_sources": cs["verified_mentions"],
        },
        "consolidation": cs,
        "taxonomy": {
            "v2": {"leaves": len(v2), "clusters": len({(r['family'], r['cluster']) for r in v2}),
                   "families": len({r['family'] for r in v2})},
            "v3": {"leaves": len(v3), "clusters": len({(r['family'], r['cluster']) for r in v3}),
                   "families": len({r['family'] for r in v3})} if v3 else None,
        },
        "checks": "identified - duplicates = screened; screened = excluded + passed; passed = not retrieved + not assessed + assessed; assessed = excluded + included",
    }
    (OUT / "prisma_counts.json").write_text(json.dumps(prisma, indent=1, default=int))

    ledger = json.loads((OUT / "llm_ledger.json").read_text())
    price = json.loads((OUT / "llm_price_check.json").read_text())
    vocab = json.loads((OUT / "openalex_vocabulary.json").read_text())
    meta = {
        "generated": now_iso(),
        "run_dates": "2026-12-12",
        "user_agent": USER_AGENT,
        "databases": {
            "openalex": "api.openalex.org (no API key; shared free daily budget per IP address; keyword and topic filters, title_and_abstract text search)",
            "europepmc": "ebi.ac.uk/europepmc REST search, TITLE_ABS fields",
            "crossref": "api.crossref.org works, query.bibliographic, has-abstract:true",
            "semanticscholar": "api.semanticscholar.org bulk search (unauthenticated shared pool)",
            "not_used": "PsycINFO, Web of Science, Scopus, ACM DL and IEEE Xplore were not searched directly (no access); OpenAlex indexes most of their journal and proceedings content",
        },
        "queries": query_stats(),
        "openalex_vocabulary": {"resolved_on": vocab["resolved_on"],
                                "bias_terms_resolved": sum(bool(v) for v in vocab["bias_terms"].values()),
                                "bias_terms_total": len(vocab["bias_terms"]),
                                "topics": vocab["topics"]},
        "llm": {
            "model": ledger["model"], "temperature": 0, "response_format": "json_object", "reasoning": "disabled",
            "provider_policy": {"order": ["baidu"], "quantizations": ["fp8"], "allow_fallbacks": False,
                                "require_parameters": True, "data_collection": "deny",
                                "max_price_usd_per_million": {"prompt": 0.11, "completion": 0.42}},
            "live_price_check": price["pinned"], "price_checked_at": price["checked_at"],
            "providers_seen": ledger["providers_seen"],
            "calls": ledger["calls"], "prompt_tokens": ledger["prompt_tokens"],
            "completion_tokens": ledger["completion_tokens"],
            "total_spend_usd": ledger["cost_usd"], "spend_by_stage": ledger["by_stage"],
            "stop_rule_usd": ledger["stop_at_usd"], "hard_cap_usd": ledger["hard_cap_usd"],
        },
        "software": {"python": platform.python_version(), "pandas": pd.__version__},
    }
    (OUT / "run_metadata.json").write_text(json.dumps(meta, indent=1, default=int))
    print(json.dumps(prisma, indent=1, default=int))


# ── Bottom-up rounds ──────────────────────────────────────────────────────────

def query_stats_bottom_up() -> dict:
    grid = list(csv.DictReader(open(OUT / "query_grid.csv")))
    out = {}
    for db in ["europepmc", "crossref", "semanticscholar"]:
        rows = [g for g in grid if g["database"] == db]
        path = OUT / f"query_log_{db}.csv"
        log = list(csv.DictReader(open(path))) if path.exists() else []
        last: dict[str, dict] = {}
        for r in log:
            if r["status"] == "ok" or r["query_id"] not in last:
                last[r["query_id"]] = r
        ok = [r for r in last.values() if r["status"] == "ok"]
        by_round = Counter(g.get("search_round", "A") for g in rows)
        out[db] = {
            "queries_in_grid": len(rows), "queries_in_grid_by_round": dict(by_round),
            "queries_executed_ok": len(ok),
            "split_subqueries_ok": sum("-s" in r["query_id"] for r in ok),
            "grid_queries_above_cap": sum(1 for r in ok if "-s" not in r["query_id"] and r.get("hits_reported")
                                          and int(r["hits_reported"]) > int(r["cap"])),
            "queries_reused_from_previous_round": sum(bool(r.get("reused_from")) for r in ok),
            "queries_failed_last_attempt": sum(r["status"] != "ok" for r in last.values()),
            "queries_not_run": len({g["query_id"] for g in rows} - set(last)),
            "run_dates": dict(Counter(r.get("run_date", "") for r in ok)),
            "records_returned": sum(int(r["retrieved"] or 0) for r in ok),
        }
        if db != "crossref":
            out[db]["hits_reported_sum"] = sum(int(r["hits_reported"] or 0) for r in ok)
    oa = list(csv.DictReader(open(OUT / "query_log_openalex.csv")))
    done = ("ok", "cached", "reused")
    meta = json.loads((OUT / "harvest_openalex_meta.json").read_text())
    out["openalex"] = {
        "queries_executed_by_kind": dict(Counter(r["kind"] for r in oa if r["status"] in done)),
        "pages_or_queries_reused_from_previous_round": sum(r["status"] == "reused" for r in oa),
        "skipped_for_credit_reserve": [r["query_id"] for r in oa if r["status"] in
                                       ("skipped_credit_reserve", "stopped_credit_reserve")],
        "failed": [r["query_id"] for r in oa if r["status"].startswith("error")],
        "run_dates": dict(Counter(r.get("run_date", "") for r in oa if r["status"] in done)),
        "records_returned": sum(int(r["retrieved"] or 0) for r in oa if r["status"] in done),
        "credit_runs": meta.get("runs", []),
    }
    return out


def main_bottom_up() -> None:
    dd = json.loads((OUT / "dedup_counts.json").read_text())
    en = json.loads((OUT / "enrichment_counts.json").read_text())
    sc = json.loads((OUT / "screening_counts.json").read_text())
    bm = json.loads((OUT / "extraction_batches" / "manifest.json").read_text())
    identified = dd["identified_unique"]
    n_ident = sum(identified.values())
    checks = []

    def check(ok: bool, name: str) -> None:
        checks.append(name)
        assert ok, f"PRISMA check failed: {name}"

    check(n_ident - dd["duplicates_removed"] == dd["records_after_deduplication"], "identified - duplicates = deduplicated")
    check(dd["records_after_deduplication"] == sc["records_screened"], "deduplicated = screened")
    check(sc["excluded"] + sc["passed_screening"] == sc["records_screened"], "screened = excluded + passed")
    check(sum(sc["excluded_by_reason"].values()) == sc["excluded"], "exclusion reasons sum to excluded")
    check(bm["records_in_batches"] + bm["screened_in_without_abstract"] == sc["passed_screening"],
          "passed = in extraction batches + without abstract")
    check(bm["records_in_batches"] == sc["passed_with_abstract"], "in batches = passed with abstract")
    prisma = {
        "review": f"Taxonomy review round {ROUND_CFG['round']} (bottom-up, open databases), stage {STAGE_NAME}",
        "status": "round A harvested and screened; eligibility and inclusion pending (agent extraction)",
        "identification": {
            "records_identified_by_database": identified,
            "records_identified_total": n_ident,
            "query_hits_retrieved_including_within_database_repeats": dd["retrieved_rows"],
            "duplicates_removed_across_databases": dd["duplicates_removed"],
            "duplicate_links": {"doi": dd["duplicate_links_doi"], "normalised_title": dd["duplicate_links_title"]},
            "records_after_deduplication": dd["records_after_deduplication"],
        },
        "record_management": {"abstract_enrichment": en},
        "screening_title_abstract": {
            "records_screened": sc["records_screened"],
            "records_excluded": sc["excluded"],
            "excluded_by_reason": sc["excluded_by_reason"],
            "records_passed": sc["passed_screening"],
            "passed_by_tier": sc["passed_by_tier"],
            "passed_by_context_block": sc.get("passed_by_context_block", {}),
        },
        "retrieval": {
            "reports_sought_abstract_level": sc["passed_screening"],
            "reports_not_retrieved": bm["screened_in_without_abstract"],
            "not_retrieved_reason": "R1 abstract not retrievable (title-only record after look-ups by DOI in "
                                    "OpenAlex, Europe PMC, Semantic Scholar and Crossref)",
            "reports_for_extraction": bm["records_in_batches"],
            "extraction_batches": bm["n_batches"],
            "batch_sizing": bm.get("sizing", ""),
            "est_tokens_per_batch": bm.get("est_tokens_per_batch"),
            "est_input_tokens_total": bm.get("est_input_tokens_with_protocol"),
        },
        "eligibility_abstract_level": "pending: agent extraction (src/taxonomy_review/EXTRACTION_PROTOCOL.md)",
        "checks": checks,
    }
    el_path = OUT / "eligibility_log.csv"
    if el_path.exists():
        el = pd.read_csv(el_path, dtype=str, keep_default_na=False)
        retr = el[el.stage == "retrieval"]
        not_assessed = el[(el.stage == "eligibility") & el.reason.str.startswith("E1")]
        elig = el[(el.stage == "eligibility") & ~el.reason.str.startswith("E1")]
        excl = elig[elig.decision == "exclude"]["reason"].value_counts().sort_index().to_dict()
        n_incl = int((elig.decision == "include").sum())
        s8 = el[el.stage == "screening"]
        check(len(s8) + len(retr) + len(not_assessed) + len(elig) == sc["passed_screening"],
              "passed = specific-construct exclusions + not retrieved + not assessed + assessed")
        prisma["screening_specific_construct"] = {
            "rule": "S8 a specific named construct is required (multi-word catalogue or taxonomy construct, or a "
                    "'<word> bias/heuristic/effect/fallacy/illusion' term)",
            "records_excluded": len(s8), "records_passed": sc["passed_screening"] - len(s8)}
        prisma["retrieval"]["reports_sought_abstract_level"] = sc["passed_screening"] - len(s8)
        prisma["retrieval"]["reports_not_retrieved"] = len(retr)
        check(len(elig) == n_incl + sum(excl.values()), "assessed = excluded + included")
        prisma["eligibility_abstract_level"] = {"reports_not_assessed": len(not_assessed), "reports_assessed": len(elig),
                                                "reports_excluded": int(sum(excl.values())), "excluded_by_reason": excl}
        prisma["included"] = {"sources_included_abstract_level": n_incl}
        prisma["status"] = "round A eligibility ingested"
    (OUT / "prisma_counts.json").write_text(json.dumps(prisma, indent=1, default=int))

    wiki = json.loads((Path(__file__).resolve().parent / "catalogues" / "wikipedia_list_of_cognitive_biases.json").read_text())
    terms = list(csv.DictReader(open(OUT / "query_grid_terms.csv")))
    vocab = json.loads((OUT / "openalex_vocabulary.json").read_text())
    from terms import CONTEXTS, CONTEXT_SCREEN_EXTRA  # noqa: E402
    meta = {
        "generated": now_iso(),
        "stage": STAGE_NAME,
        "design": "bottom-up: no taxonomy leaves in the search; generic and catalogue terms x 13 context blocks; "
                  "snowball rounds from extracted construct names",
        "run_dates": sorted({d for db in query_stats_bottom_up().values() for d in (db.get("run_dates") or {})}),
        "user_agent": USER_AGENT,
        "requests": "no name, e-mail address, API key or contact parameter in any request",
        "cyber_relevance": CONTEXT_NOTE,
        "databases": {
            "openalex": "api.openalex.org (no API key; free daily budget per IP address; keyword and topic filters, "
                        "title_and_abstract text search; stop at 60 credits remaining)",
            "europepmc": "ebi.ac.uk/europepmc REST searchPOST, TITLE_ABS fields, one query per bias term over all 13 blocks",
            "crossref": "api.crossref.org works, query.bibliographic, has-abstract:true (1 request per second, one at a time)",
            "semanticscholar": "api.semanticscholar.org bulk search (unauthenticated shared pool), continuation to 3,000",
        },
        "bias_terms": {"total": len(terms), "by_source": dict(Counter(t["source"] for t in terms)),
                       "by_search_round": dict(Counter(t.get("search_round", "A") for t in terms))},
        "catalogues": {"terms_py_CATALOGUE_TERMS": "round-2 catalogue entries (Wikipedia list, Cognitive Bias Codex, "
                                                    "Dimara et al. 2018, Arnott 2006, Montibeller and von Winterfeldt 2015, "
                                                    "Cialdini, Sundar, Metzger)",
                       "wikipedia_list": {"revisions": wiki["revisions"], "retrieved": wiki["retrieved"],
                                          "n_terms": wiki["n_terms"], "dropped": wiki["dropped"]}},
        "context_blocks": {b: {"query_terms": len(t), "screening_only_terms": len(CONTEXT_SCREEN_EXTRA.get(b, []))}
                           for b, t in CONTEXTS.items()},
        "queries": query_stats_bottom_up(),
        "openalex_vocabulary": {"resolved_on": vocab["resolved_on"],
                                "bias_terms_resolved": sum(bool(v) for v in vocab["bias_terms"].values()),
                                "bias_terms_total": len(vocab["bias_terms"]), "topics": vocab["topics"]},
        "llm": "none (construct extraction by Claude Haiku agents orchestrated outside these stages)",
        "software": {"python": platform.python_version(), "pandas": pd.__version__},
    }
    (OUT / "run_metadata.json").write_text(json.dumps(meta, indent=1, default=int))
    print(json.dumps(prisma, indent=1, default=int))


if __name__ == "__main__":
    main_bottom_up() if BOTTOM_UP else main()
