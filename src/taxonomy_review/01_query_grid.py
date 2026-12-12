"""Stage 01: build the query grid (bias and heuristic terms x security and online contexts).

Writes
  outputs/query_grid_terms.csv   every bias term with its source (generic, leaf, catalogue)
  outputs/query_grid.csv         one row per database query, with the exact query string

The OpenAlex controlled-vocabulary queries (keyword and topic filters) depend on vocabulary
resolution and are logged by stage 02 itself; the OpenAlex text searches are listed here.
"""

from __future__ import annotations

import csv
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, load_taxonomy, taxonomy_rows  # noqa: E402
from terms import (  # noqa: E402
    CATALOGUE_TERMS, CONTEXTS, GENERIC_BIAS_TERMS, LEAF_ALIASES, leaf_phrase,
)

# Headline wording of each context for Crossref, which has no Boolean operators.
CROSSREF_CONTEXT = {
    "phishing": "phishing",
    "social_engineering": "social engineering",
    "cybersecurity_behaviour": "cybersecurity behavior",
    "privacy_disclosure": "privacy disclosure",
    "misinformation_deception": "misinformation",
    "warnings_alerts": "security warning",
    "authentication": "password authentication",
    "security_compliance": "security policy compliance",
    "scams_fraud": "fraud scam",
    "human_automation_trust": "automation trust",
}

CAP = {  # records kept per query (top of the database's own relevance ranking)
    "europepmc": 1000,
    "crossref_generic": 50,
    "crossref_term": 10,
    "semanticscholar": 1000,
}


def q(term: str) -> str:
    return f'"{term}"' if (" " in term or "-" in term) else term


def bias_queries() -> list[dict]:
    """One bias query per generic term, per leaf (all its surface forms) and per catalogue term."""
    rows: list[dict] = []
    for t in GENERIC_BIAS_TERMS:
        rows.append({"bias_id": f"G:{t}", "source": "generic", "leaf": "", "terms": [t]})
    for r in taxonomy_rows(load_taxonomy()):
        leaf = r["leaf"]
        forms = [leaf_phrase(leaf)] + [a for a in LEAF_ALIASES.get(leaf, []) if a != leaf_phrase(leaf)]
        rows.append({"bias_id": f"L:{leaf}", "source": "leaf", "leaf": leaf, "terms": forms})
    seen = {t.lower() for row in rows for t in row["terms"]}
    for t, cat in CATALOGUE_TERMS:
        if t.lower() in seen:
            continue
        seen.add(t.lower())
        rows.append({"bias_id": f"C:{t}", "source": "catalogue", "leaf": "", "terms": [t], "catalogue": cat})
    return rows


def chunks(seq: list, n: int) -> list[list]:
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def main() -> None:
    bqs = bias_queries()
    with open(OUT / "query_grid_terms.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bias_id", "source", "leaf", "n_terms", "terms"])
        for b in bqs:
            w.writerow([b["bias_id"], b["source"], b["leaf"], len(b["terms"]), " | ".join(b["terms"])])

    grid: list[dict] = []
    # Europe PMC: every bias query x every context, title and abstract fields.
    for b in bqs:
        bias_block = " OR ".join(q(t) for t in b["terms"])
        for ctx, cterms in CONTEXTS.items():
            ctx_block = " OR ".join(q(t) for t in cterms)
            grid.append({
                "database": "europepmc", "bias_id": b["bias_id"], "bias_source": b["source"], "context": ctx,
                "query": f"TITLE_ABS:({bias_block}) AND TITLE_ABS:({ctx_block})", "cap": CAP["europepmc"],
            })
    # Crossref: bias head term + context headline (no Boolean support), records with abstracts.
    for b in bqs:
        for ctx in CONTEXTS:
            cap = CAP["crossref_generic"] if b["source"] == "generic" else CAP["crossref_term"]
            grid.append({
                "database": "crossref", "bias_id": b["bias_id"], "bias_source": b["source"], "context": ctx,
                "query": f"{b['terms'][0]} {CROSSREF_CONTEXT[ctx]}", "cap": cap,
            })
    # Semantic Scholar bulk search: bias blocks of 25 head terms x every context.
    blocks: list[tuple[str, str, list[str]]] = [("G:block", "generic", [b["terms"][0] for b in bqs if b["source"] == "generic"])]
    for i, ch in enumerate(chunks([b["terms"][0] for b in bqs if b["source"] == "leaf"], 25)):
        blocks.append((f"L:block{i + 1:02d}", "leaf", ch))
    for i, ch in enumerate(chunks([b["terms"][0] for b in bqs if b["source"] == "catalogue"], 25)):
        blocks.append((f"C:block{i + 1:02d}", "catalogue", ch))
    for bid, src, terms in blocks:
        bias_block = " | ".join(q(t) for t in terms)
        for ctx, cterms in CONTEXTS.items():
            ctx_block = " | ".join(q(t) for t in cterms)
            grid.append({
                "database": "semanticscholar", "bias_id": bid, "bias_source": src, "context": ctx,
                "query": f"({bias_block}) + ({ctx_block})", "cap": CAP["semanticscholar"],
                "terms": " | ".join(terms),
            })
    # OpenAlex title-and-abstract text searches (paid per page; budgeted in stage 02).
    all_ctx = " OR ".join(q(t) for c in CONTEXTS.values() for t in c)
    gen = " OR ".join(q(t) for t in GENERIC_BIAS_TERMS)
    for ctx, cterms in CONTEXTS.items():
        grid.append({
            "database": "openalex_search", "bias_id": "G:block", "bias_source": "generic", "context": ctx,
            "query": f"({gen}) AND ({' OR '.join(q(t) for t in cterms)})", "cap": 600,
        })
    for bid, src, terms in blocks[1:]:
        grid.append({
            "database": "openalex_search", "bias_id": bid, "bias_source": src, "context": "all_contexts",
            "query": f"({' OR '.join(q(t) for t in terms)}) AND ({all_ctx})", "cap": 600,
            "terms": " | ".join(terms),
        })

    # Europe PMC, combined contexts (added 12 Dec 2026 after 546 per-context queries: the service
    # answered in about 10 s per query with intermittent HTTP 5xx, so the remaining per-context
    # rows were replaced by one query per bias query over all ten context blocks). Appended at
    # the end so that earlier query IDs stay unchanged.
    for b in bqs:
        bias_block = " OR ".join(q(t) for t in b["terms"])
        grid.append({
            "database": "europepmc", "bias_id": b["bias_id"], "bias_source": b["source"],
            "context": "all_contexts", "query": f"TITLE_ABS:({bias_block}) AND TITLE_ABS:({all_ctx})",
            "cap": 5000 if b["source"] == "generic" else 1000,
        })

    for i, g in enumerate(grid):
        g["query_id"] = f"Q{i + 1:05d}"
    cols = ["query_id", "database", "bias_id", "bias_source", "context", "cap", "query", "terms"]
    with open(OUT / "query_grid.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for g in grid:
            w.writerow({c: g.get(c, "") for c in cols})
    by_db: dict[str, int] = {}
    for g in grid:
        by_db[g["database"]] = by_db.get(g["database"], 0) + 1
    print(f"bias queries: {len(bqs)} "
          f"(generic {sum(b['source'] == 'generic' for b in bqs)}, leaf {sum(b['source'] == 'leaf' for b in bqs)}, "
          f"catalogue {sum(b['source'] == 'catalogue' for b in bqs)}); contexts: {len(CONTEXTS)}")
    print("grid rows per database:", by_db)


if __name__ == "__main__":
    main()
