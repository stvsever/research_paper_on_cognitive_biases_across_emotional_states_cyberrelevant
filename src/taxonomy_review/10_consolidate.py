"""Stage 10: consolidate extracted constructs against the 200 leaves of the frozen taxonomy.

1. Deterministic mapping of every verified construct of an included record: its name, then its
   span, then spelling variants (plural, suffix bias/effect/heuristic/fallacy, 'principle'
   dropped) are looked up in the leaf alias index (terms.LEAF_ALIASES).
2. Names that remain unmatched are classified by the model in batches of 40 against the full
   taxonomy: synonym of a leaf, sub-variant of a leaf, umbrella over leaves, distinct construct,
   or not a cognitive bias. Distinct constructs get a canonical name and a suggested family and
   cluster. Responses are cached in outputs/consolidation_llm.jsonl.
3. Tables: outputs/leaf_support.csv (round-2 evidence per existing leaf), outputs/
   construct_candidates.csv (distinct constructs with their sources), outputs/mentions.csv.gz.

Independence of sources: two records are dependent when they share an OpenAlex author ID or,
failing IDs, a rare author-name token (in at most 0.3% of included records); the independent
count is the size of a greedy set of pairwise-independent records.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import BOTTOM_UP, OUT, append_jsonl, load_taxonomy, norm_text, read_jsonl, refuse_in_bottom_up, taxonomy_rows  # noqa: E402
from terms import alias_index, leaf_phrase  # noqa: E402
from evidence import independent_count, rare_author_tokens, source_id  # noqa: E402
from curation_round2 import MAPPING_OVERRIDES  # noqa: E402

CLS_PATH = OUT / "consolidation_llm.jsonl"
SUFFIXES = ["bias", "effect", "heuristic", "fallacy", "illusion", "error", "principle"]


def singular(n: str) -> str:
    n = re.sub(r"^(the|a|an) ", "", norm_text(n))
    n = re.sub(r"\b(biases)$", "bias", n)
    return re.sub(r"\b(effects|heuristics|fallacies|illusions|errors|principles)$",
                  lambda m: {"effects": "effect", "heuristics": "heuristic", "fallacies": "fallacy",
                             "illusions": "illusion", "errors": "error", "principles": "principle"}[m.group(1)], n)


def variants(n: str) -> list[str]:
    n = re.sub(r"^(the|a|an) ", "", norm_text(n))
    out = [n]
    sing = singular(n)
    out.append(sing)
    parts = sing.rsplit(" ", 1)
    if len(parts) == 2 and parts[1] in SUFFIXES:
        base = parts[0]
        out.append(base)
        out.extend(f"{base} {s}" for s in SUFFIXES)
    return list(dict.fromkeys(out))


def map_deterministic(name: str, span: str, idx: dict[str, str]) -> tuple[str, str]:
    for cand in variants(name):
        if cand in idx:
            leaf = idx[cand]
            return leaf, ("exact" if cand == norm_text(leaf_phrase(leaf)) else "alias")
    for cand in variants(span):
        if cand in idx:
            return idx[cand], "alias_span"
    return "", ""


def taxonomy_listing() -> str:
    lines = []
    for fam, clusters in load_taxonomy()["cognitive_biases_in_cyber_relevant_contexts"].items():
        lines.append(f"FAMILY {fam}")
        for clu, leaves in clusters.items():
            lines.append(f"  CLUSTER {clu}: {', '.join(leaves)}")
    return "\n".join(lines)


SYSTEM = """You consolidate construct names extracted from scientific abstracts against a fixed taxonomy of cognitive biases (families > clusters > leaf biases, listed below).

For each input name decide its relation to the taxonomy:
- "synonym": the same construct as one leaf under another name (e.g. "obedience" -> obedience_to_authority, "optimistic bias" -> optimism_bias);
- "subvariant": a narrower form, domain-specific instance or operationalisation of one leaf (e.g. "security optimism bias" -> optimism_bias, "habituation to security warnings" -> warning_habituation);
- "umbrella": a broader label covering several leaves (give them in "umbrella_of");
- "distinct": a recognised, named cognitive bias, heuristic or judgment effect that no leaf covers;
- "not_a_bias": not a cognitive bias, heuristic or judgment effect (a trait, emotion, theory, model, attack technique, generic variable, statistical bias, or vague phrase).
For synonym and subvariant give the single closest leaf key. For distinct give "canonical" (the standard name in the literature, lower case; use the same canonical for names that denote the same construct) and the best existing "family" and "cluster" keys; if no cluster fits, set "cluster" to "none" and describe the missing mechanism in "note".

Return JSON: {"items": [{"name": "...", "relation": "...", "leaf": "...", "umbrella_of": [], "canonical": "...", "family": "...", "cluster": "...", "note": "<=20 words"}]} with one item per input name, in input order.

TAXONOMY
""" + taxonomy_listing()


def classify(names: list[str]) -> None:
    done = {r["name"] for r in read_jsonl(CLS_PATH)}
    todo = [n for n in names if n not in done]
    print(f"names to classify: {len(todo)} (cached {len(done)})", flush=True)
    if not todo:
        return
    refuse_in_bottom_up("LLM classification of unmatched names (stage 10 without --no-llm)")
    from llm import Client, Ledger
    ledger = Ledger()
    client = Client(ledger, stage="consolidation", max_tokens=6000)  # stops at the 1.80 rule
    batches = [todo[i:i + 40] for i in range(0, len(todo), 40)]

    def work(batch: list[str]) -> list[dict]:
        user = "Names:\n" + "\n".join(f"{i + 1}. {n}" for i, n in enumerate(batch))
        parsed, usage, status = client.chat_json(SYSTEM, user)
        items = (parsed or {}).get("items") or []
        out = []
        by_name = {str(it.get("name", "")).strip().lower(): it for it in items if isinstance(it, dict)}
        for i, n in enumerate(batch):
            it = by_name.get(n) or (items[i] if i < len(items) and isinstance(items[i], dict) else None)
            if it is None:
                out.append({"name": n, "relation": "unclassified", "status": status})
                continue
            out.append({"name": n, "relation": it.get("relation", ""), "leaf": it.get("leaf") or "",
                        "umbrella_of": it.get("umbrella_of") or [], "canonical": (it.get("canonical") or "").lower(),
                        "family": it.get("family") or "", "cluster": it.get("cluster") or "",
                        "note": it.get("note") or "", "status": status})
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(work, batches):
            for row in res:
                if row.get("status") == "ok":
                    append_jsonl(CLS_PATH, row)
    ledger.save()
    print(f"cumulative LLM cost USD {ledger.cost:.4f}")


def main() -> None:
    idx = alias_index()
    rec = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    elig = pd.read_csv(OUT / "eligibility_log.csv", dtype=str, keep_default_na=False)
    included = set(elig.loc[elig.decision == "include", "record_id"])
    ext = {r["record_id"]: r for r in read_jsonl(OUT / "extraction.jsonl") if r.get("status") == "ok"}

    mentions = []
    for rid in sorted(included):
        e = ext[rid]
        for c in e.get("constructs", []):
            if not c.get("verified"):
                continue
            leaf, how = map_deterministic(c["name"], c["span"], idx)
            mentions.append({"record_id": rid, "name": norm_text(c["name"]), "span": c["span"], "kind": c["kind"],
                             "definition": c["definition"], "function": c["function"], "role": c["role"],
                             "context": e.get("context"), "leaf": leaf, "match": how})
    m = pd.DataFrame(mentions)
    # Unmatched names, most frequent first, so that a cost stop leaves only rare names unclassified.
    freq = m.loc[m.leaf == ""].groupby("name").record_id.nunique()
    unmatched = sorted(freq.index, key=lambda n: (-freq[n], n))
    if "--no-llm" not in sys.argv and not BOTTOM_UP:   # --no-llm: dry run on cached classifications only
        classify(unmatched)
    cls = {r["name"]: r for r in read_jsonl(CLS_PATH)}
    leaf_keys = {r["leaf"] for r in taxonomy_rows(load_taxonomy())}
    # Curated corrections of the model's classification (curation_round2.MAPPING_OVERRIDES),
    # each with its reason; they are applied to every mention with that name.
    n_overridden = 0
    for name, ov in MAPPING_OVERRIDES.items():
        key = norm_text(name)
        base = cls.get(key, {"name": key})
        cls[key] = {**base, "relation": ov["relation"], "leaf": ov.get("leaf", ""),
                    "canonical": ov.get("canonical", ""), "note": f"override: {ov['reason']}",
                    "family": ov.get("family", base.get("family", "")),
                    "cluster": ov.get("cluster", base.get("cluster", ""))}
        if ov.get("leaf") and ov["leaf"] not in leaf_keys:
            raise SystemExit(f"override for {name!r} names unknown leaf {ov['leaf']}")
        n_overridden += int((m.name == key).sum())
    # Deterministically matched names can be overridden too (e.g. a wrong alias hit).
    for name, ov in MAPPING_OVERRIDES.items():
        hit = (m.name == norm_text(name)) & (m.leaf != "")
        if hit.any():
            m.loc[hit, "leaf"] = ""

    rel, canon, leaves = [], [], []
    for row in m.itertuples(index=False):
        if row.leaf:
            rel.append(row.match)
            canon.append("")
            leaves.append(row.leaf)
            continue
        c = cls.get(row.name, {})
        r = c.get("relation", "unclassified")
        leaf = c.get("leaf", "")
        if r in ("synonym", "subvariant") and leaf not in leaf_keys:
            r = "distinct" if c.get("canonical") else "unclassified"
        if r == "distinct":
            # A 'distinct' canonical that is itself a leaf name or alias is that leaf.
            hit, _ = map_deterministic(c.get("canonical") or row.name, "", idx)
            if hit:
                r, leaf = "synonym", hit
        rel.append(r)
        leaves.append(leaf if r in ("synonym", "subvariant") else "")
        canon.append(norm_text(c.get("canonical") or row.name) if r == "distinct" else "")
    m["relation"] = rel
    m["canonical"] = canon
    sel = m.relation.isin(["synonym", "subvariant"])
    m.loc[sel, "leaf"] = [lf for lf, s in zip(leaves, sel) if s]
    # Collapse canonical spelling variants (plural, suffix) to one key.
    canon_key = {c: singular(c) for c in sorted(set(m.canonical) - {""})}
    m["canonical"] = [canon_key.get(c, c) if c else "" for c in m.canonical]
    m.to_csv(OUT / "mentions.csv.gz", index=False, compression="gzip")

    rare = rare_author_tokens(rec, included)

    def ident(rid: str) -> str:
        return source_id(rec, rid)

    # Leaf support
    rows = []
    for t in taxonomy_rows(load_taxonomy()):
        sub = m[m.leaf == t["leaf"]]
        rids = sorted(set(sub.record_id))
        n_ind, _ = independent_count(rids, rec, rare) if rids else (0, [])
        rows.append({**t, "n_records": len(rids), "n_independent": n_ind,
                     "n_records_studied": sub.loc[sub.role == "studied", "record_id"].nunique(),
                     "n_exact_or_alias": int(sub.relation.isin(["exact", "alias", "alias_span"]).sum()),
                     "n_synonym": int((sub.relation == "synonym").sum()),
                     "n_subvariant": int((sub.relation == "subvariant").sum()),
                     "surface_names": "; ".join(sorted(set(sub.name)))[:400],
                     "example_sources": "; ".join(ident(r) for r in rids[:8])})
    pd.DataFrame(rows).to_csv(OUT / "leaf_support.csv", index=False)

    # Distinct construct candidates
    cand = []
    for c, sub in m[m.relation == "distinct"].groupby("canonical"):
        rids = sorted(set(sub.record_id))
        n_ind, chosen = independent_count(rids, rec, rare)
        fam_votes = Counter(cls.get(n, {}).get("family", "") for n in sub.name)
        clu_votes = Counter(cls.get(n, {}).get("cluster", "") for n in sub.name)
        cand.append({
            "canonical": c, "n_records": len(rids), "n_independent": n_ind,
            "n_records_studied": sub.loc[sub.role == "studied", "record_id"].nunique(),
            "surface_names": "; ".join(sorted(set(sub.name)))[:300],
            "kinds": "; ".join(f"{k}:{v}" for k, v in Counter(sub.kind).most_common()),
            "functions": "; ".join(f"{k}:{v}" for k, v in Counter(sub.function).most_common()),
            "contexts": "; ".join(f"{k}:{v}" for k, v in Counter(sub.context).most_common()),
            "family_suggested": fam_votes.most_common(1)[0][0], "cluster_suggested": clu_votes.most_common(1)[0][0],
            "notes": " | ".join(sorted({cls.get(n, {}).get("note", "") for n in sub.name} - {""}))[:400],
            "definition_example": sub.definition.iloc[0],
            "sources": "; ".join(ident(r) for r in rids),
            "independent_sources": "; ".join(ident(r) for r in chosen),
            "record_ids": "; ".join(rids),
        })
    cand_cols = ["canonical", "n_records", "n_independent", "n_records_studied", "surface_names", "kinds", "functions",
                 "contexts", "family_suggested", "cluster_suggested", "notes", "definition_example", "sources",
                 "independent_sources", "record_ids"]
    cdf = pd.DataFrame(cand, columns=cand_cols).sort_values(["n_independent", "n_records"], ascending=False)
    cdf.to_csv(OUT / "construct_candidates.csv", index=False)

    summary = {
        "included_records": len(included), "verified_mentions": len(m),
        "mentions_by_relation": m.relation.value_counts().to_dict(),
        "unique_unmatched_names": len(unmatched),
        "mentions_with_curated_override": n_overridden,
        "existing_leaves_with_support": int((pd.DataFrame(rows).n_records > 0).sum()),
        "distinct_candidates": len(cdf),
        "distinct_candidates_2plus_independent": int((cdf.n_independent >= 2).sum()) if len(cdf) else 0,
    }
    (OUT / "consolidation_summary.json").write_text(json.dumps(summary, indent=1, default=int))
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
