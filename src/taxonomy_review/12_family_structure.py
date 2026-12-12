"""Stage 12: family-level check of the 11-family structure against the round-2 evidence.

Evidence, computed on the verified construct mentions of the included sources, mapped to v3
(existing leaves, synonyms and sub-variants; new leaves through their canonical names):
  coverage   sources and mentions per family, leaves with round-2 support, share of all
             mapped sources, share studied in a cyber or security-adjacent context
  function   decision-function profile of each family (the six functions of the Methods plus
             other) and the cosine similarity of the profiles (overlap of what families do)
  co-naming  Jaccard overlap of the source sets of every pair of families
  orphans    frequently named constructs that fit no leaf: candidates rejected at curation and
             the most frequent names classified as not a bias (theories, states, structures)
The written proposal (family_structure_proposal.md) quotes these numbers; family changes are
a proposal only and are not applied to v3.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, TAXONOMY_V3, load_taxonomy, norm_text, taxonomy_rows  # noqa: E402
from curation_round2 import NEW_LEAVES, REJECTED  # noqa: E402
from evidence import CYBER_CONTEXTS  # noqa: E402

FUNCTIONS = ["trust_credibility", "urgency_time_pressure", "search_evidence_evaluation",
             "privacy_disclosure_self_presentation", "compliance_exception_management",
             "authority_social_influence", "other"]


def evidence() -> dict:
    v3 = taxonomy_rows(load_taxonomy(TAXONOMY_V3))
    leaf_fam = {r["leaf"]: r["family"] for r in v3}
    leaf_clu = {r["leaf"]: r["cluster"] for r in v3}
    fams = list(dict.fromkeys(r["family"] for r in v3))
    m = pd.read_csv(OUT / "mentions.csv.gz", dtype=str, keep_default_na=False)
    canon_leaf = {norm_text(c): leaf for leaf, d in NEW_LEAVES.items() for c in d["canonicals"]}
    m["leaf_v3"] = [l if l in leaf_fam else canon_leaf.get(c, "") for l, c in zip(m.leaf, m.canonical)]
    # Mentions credited to a leaf removed in v3 follow its merge target (stage 11 change log).
    ct = pd.read_csv(OUT / "consolidation_table.csv", dtype=str, keep_default_na=False)
    merged = dict(zip(ct.loc[ct.change == "merged_into", "leaf"], ct.loc[ct.change == "merged_into", "construct_names"]))
    m["leaf_v3"] = [merged.get(l, l) for l in m.leaf_v3]
    m["family"] = [leaf_fam.get(l, "") for l in m.leaf_v3]
    mapped = m[m.family != ""]
    n_src_all = mapped.record_id.nunique()

    fam_rows = {}
    profiles = {}
    src_sets = {}
    for f in fams:
        sub = mapped[mapped.family == f]
        leaves = [r["leaf"] for r in v3 if r["family"] == f]
        sup = sub.groupby("leaf_v3").record_id.nunique()
        prof = Counter(sub.function)
        vec = np.array([prof.get(k, 0) for k in FUNCTIONS], dtype=float)
        profiles[f] = vec
        src_sets[f] = set(sub.record_id)
        fam_rows[f] = {
            "leaves_v3": len(leaves),
            "leaves_with_round2_support": int((sup > 0).sum()),
            "leaves_without_support": [l for l in leaves if l not in sup.index],
            "sources": int(sub.record_id.nunique()),
            "share_of_mapped_sources": round(sub.record_id.nunique() / max(n_src_all, 1), 3),
            "mentions": int(len(sub)),
            "share_sources_cyber_context_studied": round(
                sub[(sub.role == "studied") & sub.context.isin(CYBER_CONTEXTS)].record_id.nunique()
                / max(sub.record_id.nunique(), 1), 3),
            "function_profile": {k: int(prof.get(k, 0)) for k in FUNCTIONS},
            "dominant_function": max(FUNCTIONS[:-1], key=lambda k: prof.get(k, 0)) if len(sub) else "",
            "top_leaves": sup.sort_values(ascending=False).head(6).to_dict(),
            "cluster_sources": sub.assign(cluster=sub.leaf_v3.map(leaf_clu)).groupby("cluster").record_id.nunique().to_dict(),
        }
    cos, jac = [], []
    for a, b in combinations(fams, 2):
        va, vb = profiles[a], profiles[b]
        c = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))) if va.any() and vb.any() else 0.0
        j = len(src_sets[a] & src_sets[b]) / max(len(src_sets[a] | src_sets[b]), 1)
        cos.append({"a": a, "b": b, "cosine_function_profile": round(c, 3)})
        jac.append({"a": a, "b": b, "jaccard_sources": round(j, 3), "shared_sources": len(src_sets[a] & src_sets[b])})
    cos.sort(key=lambda x: -x["cosine_function_profile"])
    jac.sort(key=lambda x: -x["jaccard_sources"])

    notb = m[m.relation == "not_a_bias"].groupby("name").record_id.nunique().sort_values(ascending=False)
    cand = pd.read_csv(OUT / "construct_candidates.csv", dtype=str, keep_default_na=False)
    cand["n_records"] = cand.n_records.astype(int)
    rej = cand[cand.canonical.isin(REJECTED)][["canonical", "n_records", "n_independent"]]
    funcs_all = Counter(mapped.function)
    return {
        "mapped_sources": n_src_all,
        "mapped_mentions": int(len(mapped)),
        "unmapped_mentions": int(len(m) - len(mapped)),
        "function_totals": {k: int(funcs_all.get(k, 0)) for k in FUNCTIONS},
        "families": fam_rows,
        "function_profile_similarity_top": cos[:8],
        "source_overlap_top": jac[:8],
        "orphans_not_a_bias_top": notb.head(15).to_dict(),
        "rejected_candidates": [{**r, "reason": REJECTED[r["canonical"]]} for r in rej.to_dict("records")],
    }


def main() -> None:
    ev = evidence()
    (OUT / "family_structure_evidence.json").write_text(json.dumps(ev, indent=1, default=int))
    from family_proposal_text import render  # narrative, written after reading the evidence
    (OUT / "family_structure_proposal.md").write_text(render(ev))
    print(json.dumps({k: ev[k] for k in ("mapped_sources", "mapped_mentions", "unmapped_mentions")}, indent=1))


if __name__ == "__main__":
    main()
