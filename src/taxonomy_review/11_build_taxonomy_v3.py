"""Stage 11: apply the curation decisions (curation_round2.py) and write taxonomy v3.

Checks every decision against the evidence files before writing anything:
  new leaf      the construct is a distinct candidate of stage 10; at least two independent
                included sources with a DOI or OpenAlex work ID (recomputed here); family and
                cluster exist, or the cluster is a
                declared new cluster that ends up with at least three leaves; the leaf key is new
  merge         both leaves exist in v2; the reason is stated
Inclusion rule per new leaf: (a) when at least one source studies the construct in a cyber or
security-adjacent context (security, privacy, misinformation, fraud or scams, human-automation);
otherwise (b), with the decision function named in the curation entry.

Writes v3 to src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json (same structure
as v2; adopted as the taxonomy on 12 Dec 2026, v2 is read from git history, see common.py) and
outputs/consolidation_table.csv (one row per added, merged or removed leaf and per new cluster,
with source identifiers: the change log of round 2).
"""

from __future__ import annotations

import copy
import json
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, ROOT_KEY, TAXONOMY_V3, load_taxonomy, norm_text, refuse_in_bottom_up, taxonomy_rows  # noqa: E402
from curation_round2 import FLAGGED, MERGES, NEW_CLUSTERS, NEW_LEAVES  # noqa: E402
from evidence import CYBER_CONTEXTS, independent_count, rare_author_tokens, source_id  # noqa: E402


def main() -> None:
    # Stage 11 writes the adopted taxonomy file; a bottom-up round writes taxonomy_candidate.json instead.
    refuse_in_bottom_up("Stage 11 (writes the adopted taxonomy file)")
    v2 = load_taxonomy()
    v3 = copy.deepcopy(v2)
    root = v3[ROOT_KEY]
    rec = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    m = pd.read_csv(OUT / "mentions.csv.gz", dtype=str, keep_default_na=False)
    included = set(pd.read_csv(OUT / "eligibility_log.csv", dtype=str).query("decision == 'include'").record_id)
    rare = rare_author_tokens(rec, included)
    v2_leaves = {r["leaf"]: r for r in taxonomy_rows(v2)}
    rows: list[dict] = []
    problems: list[str] = []

    # New clusters (registered first so leaves can be placed in them)
    for fam, clusters in NEW_CLUSTERS.items():
        if fam not in root:
            problems.append(f"new cluster in unknown family {fam}")
            continue
        for clu, desc in clusters.items():
            if clu in root[fam]:
                problems.append(f"cluster {clu} already exists")
            root[fam][clu] = {}

    # New leaves
    for leaf, d in NEW_LEAVES.items():
        names = [norm_text(c) for c in d["canonicals"]]
        sub = m[(m.relation == "distinct") & (m.canonical.isin(names))]
        rids = sorted(set(sub.record_id))
        # Only sources with a DOI or an OpenAlex work ID count toward the two-source rule.
        rids_id = [r for r in rids if rec.loc[r, "doi"] or rec.loc[r, "openalex_id"]]
        n_ind, chosen = independent_count(rids_id, rec, rare) if rids_id else (0, [])
        fam, clu = d["family"], d["cluster"]
        if leaf in v2_leaves:
            problems.append(f"{leaf}: key already in v2")
        if n_ind < 2:
            problems.append(f"{leaf}: only {n_ind} independent sources")
        if fam not in root or clu not in root[fam]:
            problems.append(f"{leaf}: unknown placement {fam}/{clu}")
            continue
        cyber_studied = sub[(sub.role == "studied") & (sub.context.isin(CYBER_CONTEXTS))]
        rule = "a" if len(cyber_studied) else "b"
        if rule == "b" and not d.get("function"):
            problems.append(f"{leaf}: rule (b) needs a decision function")
        root[fam][clu][leaf] = {}
        rows.append({
            "change": "added", "leaf": leaf, "family": fam, "cluster": clu,
            "construct_names": "; ".join(names), "surface_names": "; ".join(sorted(set(sub.name)))[:300],
            "n_sources": len(rids), "n_independent_sources": n_ind,
            "n_sources_studied_in_cyber_context": cyber_studied.record_id.nunique(),
            "inclusion_rule": rule, "decision_function": d.get("function", ""),
            "rationale": d["rationale"],
            "independent_source_ids": "; ".join(source_id(rec, r) for r in chosen),
            "all_source_ids": "; ".join(source_id(rec, r) for r in rids),
        })

    for fam, clusters in NEW_CLUSTERS.items():
        for clu, desc in clusters.items():
            n = len(root[fam][clu])
            if n < 3:
                problems.append(f"new cluster {clu} has {n} leaves (< 3)")
            rows.append({"change": "cluster_added", "leaf": "", "family": fam, "cluster": clu,
                         "construct_names": "; ".join(root[fam][clu]), "n_sources": "", "rationale": desc})

    # Merges and removals
    for leaf, d in MERGES.items():
        if leaf not in v2_leaves or (d.get("into") and d["into"] not in v2_leaves):
            problems.append(f"merge {leaf} -> {d.get('into')}: unknown leaf")
            continue
        fam, clu = v2_leaves[leaf]["family"], v2_leaves[leaf]["cluster"]
        del root[fam][clu][leaf]
        rids = sorted(set(m.loc[m.leaf == leaf, "record_id"]))
        rows.append({"change": "merged_into" if d.get("into") else "removed", "leaf": leaf, "family": fam,
                     "cluster": clu, "construct_names": d.get("into", ""), "n_sources": len(rids),
                     "rationale": d["reason"],
                     "all_source_ids": "; ".join(source_id(rec, r) for r in rids[:20])})

    for leaf, note in FLAGGED.items():
        if leaf not in v2_leaves:
            problems.append(f"flag on unknown leaf {leaf}")
            continue
        rids = sorted(set(m.loc[m.leaf == leaf, "record_id"]))
        rows.append({"change": "flagged_kept", "leaf": leaf, "family": v2_leaves[leaf]["family"],
                     "cluster": v2_leaves[leaf]["cluster"], "n_sources": len(rids), "rationale": note})

    if problems:
        print("\n".join(problems))
        raise SystemExit("curation decisions fail the checks; nothing written")

    TAXONOMY_V3.write_text(json.dumps(v3, indent=2, ensure_ascii=False) + "\n")
    cols = ["change", "leaf", "family", "cluster", "construct_names", "surface_names", "n_sources",
            "n_independent_sources", "n_sources_studied_in_cyber_context", "inclusion_rule",
            "decision_function", "rationale", "independent_source_ids", "all_source_ids"]
    table = pd.DataFrame(rows).reindex(columns=cols)
    for c in ("n_sources", "n_independent_sources", "n_sources_studied_in_cyber_context"):
        table[c] = pd.to_numeric(table[c], errors="coerce").astype("Int64")
    table.to_csv(OUT / "consolidation_table.csv", index=False)
    t3 = taxonomy_rows(v3)
    print(f"v3: {len(t3)} leaves, {len({(r['family'], r['cluster']) for r in t3})} clusters, "
          f"{len({r['family'] for r in t3})} families; changes: "
          f"{pd.Series([r['change'] for r in rows]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
