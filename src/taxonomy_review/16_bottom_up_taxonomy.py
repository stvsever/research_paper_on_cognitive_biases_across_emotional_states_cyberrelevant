"""Stage 16 (bottom-up rounds): the review evidence behind every leaf, additional leaves, and a diagnostic.

The taxonomy v3 (the adopted file: 241 leaves, 41 clusters, 11 families) is kept as it is, including
leaves that a round does not find. This stage documents it bottom-up and proposes additions:

1. Evidence per leaf. Every verified construct name of an included source is matched to the v3
   leaves through its matching key (construct_names: case, plural, hyphenation, British and American
   spelling, possessives, a final effect / bias / heuristic) against each leaf's forms: its name, its
   label (leaf_definitions.json), its aliases (terms.LEAF_ALIASES, a synonym dictionary), the
   canonical names of the leaves added in round 2 and the forms of the v2 leaves merged into it.
   Adjudicated mappings (--adjudication: synonym or subvariant of a leaf) are added. Per leaf:
     n_sources_round3   included round-3 sources (agent extraction of this stage) naming the leaf
     n_sources_round2   included round-2 sources credited to the leaf by round 2's consolidation
                        (names, aliases, classified synonyms and sub-variants, new-leaf canonicals,
                        merges), as in stage 12; n_sources_round2_named counts name matches only
     catalogue_sources  established catalogues that list the leaf: the Wikipedia list (current
                        revision; August 2016 revision, from which the Cognitive Bias Codex was
                        compiled) and the round-2 catalogue list in terms.CATALOGUE_TERMS
   with independent counts (evidence.independent_count; sources with a DOI or OpenAlex ID) and
   example source identifiers, and the documentation class of the leaf (named in round-3 and
   round-2 sources, in one of them, or only in a catalogue).
2. Additional leaves. Names that match no leaf, are not excluded (generic category words;
   --adjudication not_a_construct) and are named by at least two independent included sources are
   candidates. Each is checked against the existing leaves (word containment of a leaf name, which
   suggests a sub-variant; definition cosine to the leaf definitions, which suggests a synonym or
   sub-variant) and placed into the best-fitting existing cluster (cosine to the cluster centroid
   of the leaf definitions). A new cluster is proposed only when at least three candidates fit no
   cluster (cosine below the 5th percentile of the existing leaves' fit to their own cluster) and
   share a mechanism (average-linkage group). Candidates that pass the checks, or that the
   adjudication marks 'add', enter taxonomy_candidate.json (v3 plus additions; same shape as the
   adopted file). near_duplicates_shortlist.csv and new_leaf_candidates.csv carry a 'decision'
   column for the adjudication.
3. Diagnostic only (does not build the hierarchy): the name groups with at least two independent
   sources are embedded (mean of their definition embeddings, sentence-transformers/all-MiniLM-L6-v2,
   local), clustered (Ward, k by silhouette, every cluster at least 3 leaves; families from the
   cluster centroids), bootstrapped (200 resamples of each group's definitions) and compared with v3
   (adjusted Rand index over the v3 leaves present in both); the silhouette of v3's own clusters in
   the same embedding space is given for reference.

Usage:
  python 16_bottom_up_taxonomy.py --stage 24_taxonomy_review_round3 [--adjudication FILE]
  dry run on the round-2 extraction (round 2's cached name classification stands in for the
  adjudication):
  python 16_bottom_up_taxonomy.py --stage 24_taxonomy_review_round3 --extraction-stage 21_taxonomy_review_round2 \\
         --round2-adjudication --out-dir src/review_stages/24_taxonomy_review_round3/outputs/dry_run_round2

Adjudication file (CSV): name, decision, leaf, cluster, family, reason. decision is one of synonym,
subvariant (with leaf), umbrella, not_a_construct, add (with cluster and family, optional), merge_with
(with leaf = the candidate leaf key it joins).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, ROOT, ROOT_KEY, STAGES_DIR, TAXONOMY_V3, load_taxonomy, now_iso, read_jsonl, taxonomy_rows  # noqa: E402
from construct_names import SUFFIXES, generic_keys, key, key_with_suffix, label, slug, spelling_form  # noqa: E402
from evidence import independent_count, rare_author_tokens  # noqa: E402
from terms import CATALOGUE_TERMS, LEAF_ALIASES, WIKIPEDIA_CATALOGUE, leaf_phrase  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_INDEPENDENT = 2
MIN_CLUSTER = 3
MAX_DEFS = 60
SEED = 20261215
ROUND2 = STAGES_DIR / "21_taxonomy_review_round2" / "outputs"
LEAF_DEFS = ROOT / "src/ontologies/taxonomy/leaf_definitions.json"
SYNONYM_COS = 0.75          # definition cosine to an existing leaf that flags a probable synonym or sub-variant


# ── v3 and its names ───────────────────────────────────────────────────────────

def v3_table() -> pd.DataFrame:
    from curation_round2 import MERGES, NEW_LEAVES
    defs = json.loads(LEAF_DEFS.read_text())
    rows = []
    for r in taxonomy_rows(load_taxonomy(TAXONOMY_V3)):
        leaf = r["leaf"]
        d = defs.get(leaf, {})
        forms = [leaf_phrase(leaf), leaf.replace("_", " "), d.get("label", "")] + LEAF_ALIASES.get(leaf, [])
        forms += NEW_LEAVES.get(leaf, {}).get("canonicals", [])
        for old, mg in MERGES.items():
            if mg.get("into") == leaf:
                forms += [leaf_phrase(old), old.replace("_", " ")] + LEAF_ALIASES.get(old, [])
        rows.append({"leaf": leaf, "family": r["family"], "cluster": r["cluster"], "label": d.get("label", leaf),
                     "definition": d.get("definition", ""), "forms": [f for f in dict.fromkeys(forms) if f]})
    return pd.DataFrame(rows)


VARIANT_SUFFIXES = ("bias", "effect", "heuristic", "fallacy", "illusion", "error", "principle")


def variant_keys(name: str) -> list[str]:
    """Keys of the suffix variants that round 2's stage 10 also tried (bias, effect, heuristic, fallacy,
    illusion, error, principle replaced or dropped)."""
    toks = spelling_form(name).split()
    base = toks[:-1] if len(toks) >= 2 and toks[-1] in VARIANT_SUFFIXES else toks
    forms = [" ".join(base)] + [" ".join(base + [s]) for s in VARIANT_SUFFIXES]
    return [f.replace(" ", "") for f in forms if f]


def name_index(v3: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    """Key with suffix -> leaf and suffix-free key -> leaf; keys claimed by two leaves are left out."""
    full: dict[str, set[str]] = defaultdict(set)
    stripped: dict[str, set[str]] = defaultdict(set)
    for r in v3.itertuples(index=False):
        for f in r.forms:
            full[key_with_suffix(f)].add(r.leaf)
            stripped[key(f)].add(r.leaf)
    return ({k: next(iter(v)) for k, v in full.items() if len(v) == 1},
            {k: next(iter(v)) for k, v in stripped.items() if len(v) == 1})


def catalogue_keys() -> dict[str, set[str]]:
    """Catalogue -> matching keys of its entries."""
    wiki = json.loads(WIKIPEDIA_CATALOGUE.read_text())
    out: dict[str, set[str]] = {"wikipedia_list_current": set(), "wikipedia_list_2016_codex_source": set(),
                                "terms_catalogue_round2": {key(t) for t, _ in CATALOGUE_TERMS}}
    for e in wiki["terms"]:
        names = [e["term"]] + e.get("listed_as", [])
        if "current" in e["revisions"]:
            out["wikipedia_list_current"] |= {key(n) for n in names}
        if "2016" in e["revisions"]:
            out["wikipedia_list_2016_codex_source"] |= {key(n) for n in names}
    return out


# ── mentions of an extraction stage ───────────────────────────────────────────

def load_mentions(src: Path) -> tuple[pd.DataFrame, set[str], pd.DataFrame]:
    rec = pd.read_csv(src / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    el = pd.read_csv(src / "eligibility_log.csv", dtype=str, keep_default_na=False)
    included = set(el.loc[el.decision == "include", "record_id"])
    rows = []
    for r in read_jsonl(src / "extraction.jsonl"):
        if r.get("status") != "ok" or r["record_id"] not in included:
            continue
        for c in r.get("constructs", []):
            if not c.get("verified"):
                continue
            defs = [d for d in [c.get("gloss") or c.get("definition") or "",
                                c.get("definition_span") if c.get("definition_span_verified") else ""] if d]
            rows.append({"record_id": r["record_id"], "name": label(c["name"]), "definitions": defs,
                         "role": c.get("role", ""), "context": r.get("context", "")})
    return pd.DataFrame(rows, columns=["record_id", "name", "definitions", "role", "context"]), included, rec


def round2_standin() -> dict[str, dict]:
    """Dry run: round 2's cached LLM classification, its curation (new leaves by canonical name, rejected
    candidates) and curated overrides as a stand-in adjudication."""
    from common import norm_text
    from curation_round2 import MAPPING_OVERRIDES, MERGES, NEW_LEAVES, REJECTED
    canon_leaf = {norm_text(c): leaf for leaf, d in NEW_LEAVES.items() for c in d["canonicals"]}
    rejected = {norm_text(c): why for c, why in REJECTED.items()}
    adj: dict[str, dict] = {}
    for r in read_jsonl(ROUND2 / "consolidation_llm.jsonl"):
        rel = r.get("relation")
        canon = norm_text(r.get("canonical") or "")
        if rel in ("not_a_bias", "umbrella"):
            adj[key(r["name"])] = {"decision": "not_a_construct" if rel == "not_a_bias" else "umbrella"}
        elif rel in ("synonym", "subvariant") and r.get("leaf"):
            adj[key(r["name"])] = {"decision": rel, "leaf": MERGES.get(r["leaf"], {}).get("into", r["leaf"])}
        elif rel == "distinct" and canon in canon_leaf:
            adj[key(r["name"])] = {"decision": "synonym", "leaf": canon_leaf[canon]}
        elif rel == "distinct" and canon in rejected:
            adj[key(r["name"])] = {"decision": "not_a_construct", "reason": f"rejected at round-2 curation: {rejected[canon]}"}
    for name, ov in MAPPING_OVERRIDES.items():
        canon = norm_text(ov.get("canonical") or "")
        if ov["relation"] == "not_a_bias":
            adj[key(name)] = {"decision": "not_a_construct"}
        elif ov["relation"] in ("synonym", "subvariant") and ov.get("leaf"):
            adj[key(name)] = {"decision": ov["relation"], "leaf": MERGES.get(ov["leaf"], {}).get("into", ov["leaf"])}
        elif ov["relation"] == "distinct" and canon in canon_leaf:
            adj[key(name)] = {"decision": "synonym", "leaf": canon_leaf[canon]}
        elif ov["relation"] == "distinct" and canon in rejected:
            adj[key(name)] = {"decision": "not_a_construct", "reason": f"rejected at round-2 curation: {rejected[canon]}"}
    return adj


def map_mentions(m: pd.DataFrame, v3: pd.DataFrame, adj: dict[str, dict]) -> pd.DataFrame:
    full, stripped = name_index(v3)
    leaves = set(v3.leaf)
    generic = generic_keys()
    m = m.copy()
    # merge_with: a candidate name joins another candidate (its 'leaf' field holds that candidate's name),
    # so that both surface forms are counted as one construct.
    m["key"] = [key((adj.get(key(n)) or {}).get("leaf") or n) if (adj.get(key(n)) or {}).get("decision") == "merge_with"
                else key(n) for n in m.name]
    leaf_col, how_col, excl_col = [], [], []
    for n, k in zip(m.name, m.key):
        a = adj.get(k) or {}
        if (adj.get(key(n)) or {}).get("decision") == "merge_with":
            n = (adj.get(key(n)) or {}).get("leaf") or n
        hit = full.get(key_with_suffix(n)) or stripped.get(k)
        how = "name"
        if not hit:                                # suffix variants, as round 2's deterministic mapping
            hits = {full[v] for v in variant_keys(n) if v in full}
            hit = next(iter(hits)) if len(hits) == 1 else ""
            how = "name (suffix variant)"
        if hit:                                    # a name of a leaf is that leaf
            leaf_col.append(hit), how_col.append(how), excl_col.append("")
        elif k in generic:
            leaf_col.append(""), how_col.append(""), excl_col.append("generic category word")
        elif a.get("decision") in ("not_a_construct", "umbrella"):
            leaf_col.append(""), how_col.append(""), excl_col.append(a["decision"])
        elif a.get("decision") in ("synonym", "subvariant") and a.get("leaf") in leaves:
            leaf_col.append(a["leaf"]), how_col.append(a["decision"]), excl_col.append("")
        else:
            leaf_col.append(""), how_col.append(""), excl_col.append("")
    m["leaf"], m["how"], m["excluded"] = leaf_col, how_col, excl_col
    return m


def evidence_sets(sub: pd.DataFrame, rec: pd.DataFrame, rare: set[str]) -> dict:
    rids = sorted(set(sub.record_id))
    rids_id = [r for r in rids if r in rec.index and (rec.at[r, "doi"] or rec.at[r, "openalex_id"])]
    n_ind, chosen = independent_count(rids_id, rec, rare) if rids_id else (0, [])
    return {"records": rids, "n": len(rids), "n_with_id": len(rids_id), "n_independent": n_ind, "independent": chosen}


CYBER_CONTEXTS_ALL = {"security", "privacy", "fraud_scam", "misinformation", "influence_operations",
                      "online_persuasion", "human_automation"}


def rank_examples(rids: list[str], sub: pd.DataFrame) -> list[str]:
    """Sources ordered for citation: the construct studied in a cyber context first, then studied, then
    mentioned (ties by record id)."""
    studied = set(sub.loc[sub.role == "studied", "record_id"]) if "role" in sub else set()
    cyber = set(sub.loc[sub.context.isin(CYBER_CONTEXTS_ALL), "record_id"]) if "context" in sub else set()
    return sorted(rids, key=lambda r: (-(r in studied and r in cyber), -(r in studied), r))


def source_ids(rids: list[str], rec: pd.DataFrame, k: int = 5) -> str:
    out = []
    for r in rids:
        if r not in rec.index:
            continue
        if rec.at[r, "doi"]:
            out.append(f"doi:{rec.at[r, 'doi']}")
        elif rec.at[r, "openalex_id"]:
            out.append(f"openalex:{rec.at[r, 'openalex_id']}")
        if len(out) >= k:
            break
    return "; ".join(out)


def round2_evidence(v3: pd.DataFrame) -> tuple[dict[str, set[str]], dict[str, set[str]], pd.DataFrame, set[str]]:
    """Round 2's own credit of sources to v3 leaves (as stage 12) and the name-only subset."""
    from curation_round2 import MERGES, NEW_LEAVES
    from common import norm_text
    m = pd.read_csv(ROUND2 / "mentions.csv.gz", dtype=str, keep_default_na=False)
    rec = pd.read_csv(ROUND2 / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    el = pd.read_csv(ROUND2 / "eligibility_log.csv", dtype=str, keep_default_na=False)
    inc = set(el.loc[el.decision == "include", "record_id"])
    leaves = set(v3.leaf)
    canon = {norm_text(c): leaf for leaf, d in NEW_LEAVES.items() for c in d["canonicals"]}
    merged = {k: v["into"] for k, v in MERGES.items() if v.get("into")}
    lv = [l if l in leaves else canon.get(c, "") for l, c in zip(m.leaf, m.canonical)]
    m["leaf_v3"] = [merged.get(x, x) for x in lv]
    full, stripped = name_index(v3)
    m["named"] = [bool((full.get(key_with_suffix(n)) or stripped.get(key(n))) == lv3) if lv3 else False
                  for n, lv3 in zip(m.name, m.leaf_v3)]
    broad, named = defaultdict(set), defaultdict(set)
    for r in m.itertuples(index=False):
        if r.leaf_v3:
            broad[r.leaf_v3].add(r.record_id)
            if r.named:
                named[r.leaf_v3].add(r.record_id)
    frames = {leaf: sub[["record_id", "role", "context", "name", "relation", "named"]]
              for leaf, sub in m[m.leaf_v3 != ""].groupby("leaf_v3")}
    return broad, named, rec, inc, frames


# ── embeddings ─────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str], cache: Path) -> dict[str, np.ndarray]:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    store: dict[str, np.ndarray] = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        store = dict(zip(z["texts"].tolist(), z["vectors"]))
    todo = sorted({t for t in texts if t and t not in store})
    if todo:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL, device="cpu")
        vecs = model.encode(todo, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        store.update(zip(todo, vecs))
        np.savez_compressed(cache, texts=np.array(list(store), dtype=object), vectors=np.array(list(store.values())))
    return store


def mean_vec(defs: list[str], store: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    uniq = [d for d in dict.fromkeys(defs) if d in store] or []
    if len(uniq) > MAX_DEFS:
        uniq = [uniq[i] for i in sorted(rng.choice(len(uniq), MAX_DEFS, replace=False))]
    mat = np.array([store[d] for d in uniq]) if uniq else np.zeros((1, 384))
    v = mat.mean(axis=0)
    return v / (np.linalg.norm(v) or 1.0), mat


def _words(name: str) -> set[str]:
    toks = spelling_form(name).split()
    return {t for t in toks if t not in SUFFIXES} or set(toks)


# ── diagnostic clustering ─────────────────────────────────────────────────────

def _enforce_min(labels: np.ndarray, X: np.ndarray, min_size: int = MIN_CLUSTER) -> np.ndarray:
    labels = labels.copy()
    while True:
        counts = Counter(labels)
        small = [c for c, n in counts.items() if n < min_size]
        if not small or len(counts) == 1:
            break
        c = min(small, key=lambda x: (counts[x], x))
        cent = {k: X[labels == k].mean(axis=0) for k in counts if k != c}
        v = X[labels == c].mean(axis=0)
        best = max(cent, key=lambda k: float(v @ cent[k]) / (np.linalg.norm(cent[k]) * np.linalg.norm(v) + 1e-12))
        labels[labels == c] = best
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def cut(Z, k: int, X: np.ndarray) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster
    return _enforce_min(fcluster(Z, k, criterion="maxclust") - 1, X)


def families_of(X: np.ndarray, clusters: np.ndarray, F: int) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage
    C = np.array([X[clusters == c].mean(axis=0) for c in range(clusters.max() + 1)])
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    fam = np.arange(len(C)) if len(C) <= F else fcluster(linkage(C, method="ward"), F, criterion="maxclust") - 1
    _, fam = np.unique(fam, return_inverse=True)
    return fam[clusters]


def diagnostic_clustering(X: np.ndarray, mats: list[np.ndarray], n_boot: int, rng: np.random.Generator) -> dict:
    from scipy.cluster.hierarchy import linkage
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    n = len(X)
    Z = linkage(X, method="ward")
    k_lo, k_hi = max(6, n // 12), max(7, n // 4)
    curve = []
    for k in range(k_lo, k_hi + 1):
        lab = cut(Z, k, X)
        if lab.max() >= 1:
            curve.append({"k_requested": k, "clusters": int(lab.max() + 1),
                          "silhouette": round(float(silhouette_score(X, lab, metric="cosine")), 4)})
    best = max(curve, key=lambda r: (r["silhouette"], -r["k_requested"]))
    k = best["k_requested"]
    clusters = cut(Z, k, X)
    fam_curve = []
    for F in range(6, min(16, clusters.max()) + 1):
        fam = families_of(X, clusters, F)
        if fam.max() >= 1:
            fam_curve.append({"F": F, "families": int(fam.max() + 1),
                              "silhouette": round(float(silhouette_score(X, fam, metric="cosine")), 4)})
    fbest = max(fam_curve, key=lambda r: (r["silhouette"], -r["F"]))
    F = fbest["F"]
    families = families_of(X, clusters, F)
    ari_c, ari_f = [], []
    jac = np.zeros(clusters.max() + 1)
    members = [set(np.where(clusters == c)[0]) for c in range(clusters.max() + 1)]
    for _ in range(n_boot):
        Xb = []
        for mat in mats:
            v = mat[rng.integers(0, len(mat), len(mat))].mean(axis=0)
            Xb.append(v / (np.linalg.norm(v) or 1.0))
        Xb = np.array(Xb)
        cb = cut(linkage(Xb, method="ward"), k, Xb)
        ari_c.append(adjusted_rand_score(clusters, cb))
        ari_f.append(adjusted_rand_score(families, families_of(Xb, cb, F)))
        bm = [set(np.where(cb == d)[0]) for d in range(cb.max() + 1)]
        for c, A in enumerate(members):
            jac[c] += max(len(A & B) / len(A | B) for B in bm)
    jac /= max(n_boot, 1)

    def q(a):
        return {"mean": round(float(np.mean(a)), 3), "p05": round(float(np.percentile(a, 5)), 3),
                "p95": round(float(np.percentile(a, 95)), 3)} if len(a) else {}

    return {"clusters": clusters, "families": families,
            "diagnostics": {"linkage": "Ward on unit-length mean definition embeddings", "n_name_groups": n,
                            "k_range": [k_lo, k_hi], "silhouette_curve_clusters": curve, "chosen_k": k,
                            "n_clusters": int(clusters.max() + 1), "silhouette_clusters": best["silhouette"],
                            "silhouette_curve_families": fam_curve, "chosen_F": F,
                            "n_families": int(families.max() + 1), "silhouette_families": fbest["silhouette"],
                            "bootstrap_resamples": n_boot, "bootstrap_ari_clusters": q(ari_c),
                            "bootstrap_ari_families": q(ari_f),
                            "clusters_unstable_jaccard_below_0_5": int((jac < 0.5).sum()),
                            "cluster_jaccard_stability": [round(float(x), 3) for x in jac]}}


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    from curation_round2 import REJECTED
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction-stage", default="", help="stage whose agent extraction is analysed (default: current)")
    ap.add_argument("--out-dir", default=str(OUT / "taxonomy_evidence"))
    ap.add_argument("--adjudication", default="", help="CSV: name, decision, leaf, cluster, family, reason")
    ap.add_argument("--round2-adjudication", action="store_true",
                    help="dry run: round 2's cached classification stands in for the adjudication")
    ap.add_argument("--bootstrap", type=int, default=200)
    args = ap.parse_args()
    ext_stage = (STAGES_DIR / args.extraction_stage / "outputs") if args.extraction_stage else OUT
    is_round3 = ext_stage.resolve() != ROUND2.resolve()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    v3 = v3_table()
    adj: dict[str, dict] = {}
    adj_source = "none"
    if args.round2_adjudication:
        adj.update(round2_standin())
        adj_source = "round 2's cached LLM name classification and curated overrides (dry-run stand-in)"
    if args.adjudication:
        for r in csv.DictReader(open(args.adjudication)):
            adj[key(r["name"])] = {k: (r.get(k) or "") for k in ("decision", "leaf", "cluster", "family", "reason")}
        adj_source = f"adjudication file {Path(args.adjudication).name}"

    # 1. evidence per leaf
    m, included, rec = load_mentions(ext_stage)
    m = map_mentions(m, v3, adj)
    rare = rare_author_tokens(rec, included)
    r2_broad, r2_named, rec2, inc2, r2_frames = round2_evidence(v3)
    rare2 = rare_author_tokens(rec2, inc2)
    cats = catalogue_keys()

    def grid_terms(path: Path) -> list[tuple[str, str]]:
        if not path.exists():
            return []
        return [(t, row["source"]) for row in csv.DictReader(open(path)) for t in row["terms"].split(" | ")
                if row["source"] != "generic"]

    terms_r3 = grid_terms(OUT / "query_grid_terms.csv")             # round 3 (this stage), all search rounds
    terms_r2 = grid_terms(ROUND2 / "query_grid_terms.csv")
    ev_rows = []
    for r in v3.itertuples(index=False):
        sub = m[m.leaf == r.leaf]
        e = evidence_sets(sub, rec, rare)
        e_named = evidence_sets(sub[sub.how.str.startswith("name")], rec, rare)
        b = evidence_sets(pd.DataFrame({"record_id": sorted(r2_broad.get(r.leaf, set()))}), rec2, rare2)
        nm = r2_named.get(r.leaf, set())
        fkeys = {key(f) for f in r.forms}
        cat = [c for c, ks in cats.items() if fkeys & ks]
        hit3 = sorted({t for t, _src in terms_r3 if key(t) in fkeys})
        hit2 = sorted({t for t, _src in terms_r2 if key(t) in fkeys})
        row = {"leaf": r.leaf, "label": r.label, "status": "v3", "family": r.family, "cluster": r.cluster,
               "searched_by_name_round3": bool(hit3), "search_terms_round3": " | ".join(hit3),
               "searched_by_name_round2": bool(hit2)}
        if is_round3:
            row.update({"n_sources_round3": e["n"], "n_independent_round3": e["n_independent"],
                        "n_sources_round3_named": e_named["n"]})
            ids3 = source_ids(rank_examples(e["independent"], sub), rec, 3)
        else:
            ids3 = ""
        if not is_round3:
            row.update({"n_sources_round3": "", "n_independent_round3": "", "n_sources_round3_named": "",
                        "n_sources_dryrun_name_or_standin_match": e["n"]})
        row.update({"n_sources_round2": b["n"], "n_independent_round2": b["n_independent"],
                    "n_sources_round2_named": len(nm)})
        union = sorted(set(e["records"] if is_round3 else []) | r2_broad.get(r.leaf, set()))
        row["n_sources_total"] = len(union)
        row["catalogue_sources"] = "; ".join(cat)
        in3, in2 = bool(is_round3 and e["n"]), bool(b["n"])
        row["documentation"] = ("round 3 and round 2 sources" if in3 and in2 else "round 3 sources" if in3 else
                                "round 2 sources" if in2 else "catalogue only" if cat else "not documented")
        ids2 = source_ids(rank_examples(b["independent"], r2_frames.get(r.leaf, pd.DataFrame(columns=["record_id", "role", "context"]))),
                          rec2, 3 if is_round3 else 5)
        row["example_source_ids"] = "; ".join(x for x in [ids3, ids2] if x)
        ev_rows.append(row)
    ev = pd.DataFrame(ev_rows)

    # 2. additional leaves
    store = embed_texts(list(v3.definition) + [d for ds in m.definitions for d in ds], out / "definition_embeddings.npz")
    V3 = np.array([store[d] if d in store else np.zeros(384) for d in v3.definition])
    clusters_v3 = list(dict.fromkeys(zip(v3.family, v3.cluster)))
    cent = []
    for fam, clu in clusters_v3:
        c = V3[(v3.family == fam).values & (v3.cluster == clu).values].mean(axis=0)
        cent.append(c / (np.linalg.norm(c) or 1.0))
    cent = np.array(cent)
    own_fit = []                                   # leave-one-out fit of each v3 leaf to its own cluster
    for i, r in enumerate(v3.itertuples(index=False)):
        mask = (v3.family == r.family).values & (v3.cluster == r.cluster).values
        mask[i] = False
        if mask.sum():
            c = V3[mask].mean(axis=0)
            own_fit.append(float(V3[i] @ (c / (np.linalg.norm(c) or 1.0))))
    fit_floor = float(np.percentile(own_fit, 5))

    un = m[(m.leaf == "") & (m.excluded == "")]
    # Every unmatched name group, with its nearest leaves, for the adjudication of synonyms and
    # sub-variants (which credit their sources to the leaf) and of names that are not a construct.
    um_rows = []
    for k, sub in un.groupby("key"):
        names = Counter(sub.name)
        vec, _ = mean_vec([d for ds in sub.definitions for d in ds], store, rng)
        sims = V3 @ vec
        top = np.argsort(-sims)[:3]
        um_rows.append({"name": names.most_common(1)[0][0], "key": k, "n_records": sub.record_id.nunique(),
                        "surface_names": " | ".join(n for n, _ in names.most_common()),
                        "definition_example": (sub.definitions.iloc[0] or [""])[0][:200],
                        "nearest_v3_leaves": "; ".join(f"{v3.leaf[i]} ({sims[i]:.2f})" for i in top),
                        "decision": "", "leaf": "", "cluster": "", "family": "", "reason": ""})
    pd.DataFrame(um_rows, columns=["name", "key", "n_records", "surface_names", "definition_example",
                                   "nearest_v3_leaves", "decision", "leaf", "cluster", "family", "reason"]).sort_values(
        "n_records", ascending=False).to_csv(out / "unmatched_names.csv", index=False)
    cand_rows, cand_vecs, cand_mats = [], [], []
    v3_words = [(r.leaf, _words(r.label), {w for f in r.forms for w in _words(f)}) for r in v3.itertuples(index=False)]
    for k, sub in un.groupby("key"):
        e = evidence_sets(sub, rec, rare)
        if e["n_independent"] < MIN_INDEPENDENT:
            continue
        names = Counter(sub.name)
        lab = names.most_common(1)[0][0]
        vec, mat = mean_vec([d for ds in sub.definitions for d in ds], store, rng)
        sims = V3 @ vec
        top = np.argsort(-sims)[:3]
        w = _words(lab)
        contained = [leaf for leaf, lw, _ in v3_words if lw and lw < w]
        csims = cent @ vec
        order = np.argsort(-csims)
        flags = []
        if contained:
            flags.append("contains the name of leaf " + ", ".join(contained[:3]) + " (sub-variant?)")
        if sims[top[0]] >= SYNONYM_COS:
            flags.append(f"definition close to leaf {v3.leaf[top[0]]} ({sims[top[0]]:.2f}; synonym or sub-variant?)")
        rej = REJECTED.get(lab) or next((REJECTED[n] for n in names if n in REJECTED), "")
        if rej:
            flags.append(f"rejected at round-2 curation: {rej}")
        a = adj.get(k) or {}
        cand_rows.append({
            "candidate": lab, "leaf": slug(lab), "key": k, "n_records": e["n"], "n_independent": e["n_independent"],
            "surface_names": " | ".join(n for n, _ in names.most_common()),
            "definition_example": (sub.definitions.iloc[0] or [""])[0][:250],
            "nearest_v3_leaves": "; ".join(f"{v3.leaf[i]} ({sims[i]:.2f})" for i in top),
            "best_cluster": clusters_v3[order[0]][1], "best_family": clusters_v3[order[0]][0],
            "cluster_cosine": round(float(csims[order[0]]), 3),
            "margin_to_second_cluster": round(float(csims[order[0]] - csims[order[1]]), 3),
            "fits_existing_cluster": bool(csims[order[0]] >= fit_floor),
            "flags": " | ".join(flags), "auto_status": "check" if flags else "pass",
            "decision": a.get("decision", ""),
            "independent_source_ids": source_ids(rank_examples(e["independent"], sub), rec, 10),
            "record_ids": "; ".join(e["records"])})
        cand_vecs.append(vec)
        cand_mats.append(mat)
    cand = pd.DataFrame(cand_rows)
    new_clusters: dict[str, tuple[str, list[str]]] = {}
    if len(cand):
        orphans = [i for i in range(len(cand)) if not cand.fits_existing_cluster[i] and cand.auto_status[i] == "pass"]
        if len(orphans) >= MIN_CLUSTER:
            Xo = np.array([cand_vecs[i] for i in orphans])
            grp = fcluster(linkage(Xo, method="average", metric="cosine"), 0.5, criterion="distance")
            for g in sorted(set(grp)):
                idx = [orphans[j] for j in range(len(orphans)) if grp[j] == g]
                if len(idx) >= MIN_CLUSTER:
                    c = np.mean([cand_vecs[i] for i in idx], axis=0)
                    fam_c = {}
                    for (fam, _clu), cv in zip(clusters_v3, cent):
                        fam_c.setdefault(fam, []).append(cv)
                    fam_best = max(fam_c, key=lambda f: float(np.mean(fam_c[f], axis=0) @ c))
                    name = "new_cluster_" + "_".join(slug(cand.candidate[i]).split("_")[0] for i in idx[:3])
                    new_clusters[name] = (fam_best, [cand.leaf[i] for i in idx])
                    for i in idx:
                        cand.loc[i, ["best_cluster", "best_family"]] = [name, fam_best]
        cand["placement"] = ["new cluster (proposed)" if c.startswith("new_cluster_") else
                             ("existing cluster" if f else "existing cluster (weak fit)")
                             for c, f in zip(cand.best_cluster, cand.fits_existing_cluster)]
        add = cand[(cand.decision == "add") | ((cand.decision == "") & (cand.auto_status == "pass"))]
        cand = cand.sort_values(["auto_status", "n_independent"], ascending=[False, False])
    else:
        add = cand
    cand.to_csv(out / "new_leaf_candidates.csv", index=False)

    # near-duplicate shortlist: candidates against existing leaves and against each other
    pairs = []
    for i, r in enumerate(cand_rows):
        w = _words(r["candidate"])
        sims = V3 @ cand_vecs[i]
        for j, (leaf, lw, fw) in enumerate(v3_words):
            jac = len(w & lw) / len(w | lw) if w | lw else 0.0
            contain = bool(w & lw) and (w <= lw or lw <= w)
            if contain or jac >= 0.5 or sims[j] >= 0.7:
                pairs.append({"pair_type": "candidate-v3_leaf", "name_a": r["candidate"], "name_b": leaf,
                              "n_independent_a": r["n_independent"], "word_jaccard": round(jac, 3),
                              "word_containment": contain, "definition_cosine": round(float(sims[j]), 3),
                              "definition_b": v3.definition[j][:200], "decision": ""})
        for j in range(i + 1, len(cand_rows)):
            r2 = cand_rows[j]
            w2 = _words(r2["candidate"])
            jac = len(w & w2) / len(w | w2) if w | w2 else 0.0
            contain = bool(w & w2) and (w <= w2 or w2 <= w)
            cos = float(cand_vecs[i] @ cand_vecs[j])
            ratio = SequenceMatcher(None, r["key"], r2["key"]).ratio()
            if contain or jac >= 0.5 or ratio >= 0.85 or cos >= 0.85:
                pairs.append({"pair_type": "candidate-candidate", "name_a": r["candidate"], "name_b": r2["candidate"],
                              "n_independent_a": r["n_independent"], "n_independent_b": r2["n_independent"],
                              "word_jaccard": round(jac, 3), "word_containment": contain, "char_ratio": round(ratio, 3),
                              "definition_cosine": round(cos, 3), "decision": ""})
    pairs_df = pd.DataFrame(pairs)
    if len(pairs_df):
        pairs_df = pairs_df.sort_values(["pair_type", "definition_cosine"], ascending=[True, False])
    pairs_df.to_csv(out / "near_duplicates_shortlist.csv", index=False)

    # taxonomy_candidate.json: v3 plus additions
    tax = load_taxonomy(TAXONOMY_V3)
    root = tax[ROOT_KEY]
    for r in add.itertuples(index=False):
        fam, clu = (r.best_family, r.best_cluster)
        a = adj.get(r.key) or {}
        if a.get("decision") == "add" and a.get("cluster"):
            fam, clu = a.get("family") or fam, a["cluster"]
        root.setdefault(fam, {}).setdefault(clu, {})[r.leaf] = {}
    (out / "taxonomy_candidate.json").write_text(json.dumps(tax, indent=2, ensure_ascii=False) + "\n")
    for r in add.itertuples(index=False):
        ev_rows.append({"leaf": r.leaf, "label": r.candidate, "status": "new (pending adjudication)"
                        if r.decision != "add" else "new", "family": r.best_family, "cluster": r.best_cluster,
                        **({"n_sources_round3": r.n_records, "n_independent_round3": r.n_independent}
                           if is_round3 else {"n_sources_dryrun_name_or_standin_match": r.n_records}),
                        "documentation": "round 3 sources" if is_round3 else "dry run",
                        "example_source_ids": "; ".join(r.independent_source_ids.split("; ")[:5])})
    # The full trail: every included source credited to every leaf, per round, by identifier.
    trail = []

    def sid(rid: str, rr: pd.DataFrame) -> str:
        if rid in rr.index and rr.at[rid, "doi"]:
            return f"doi:{rr.at[rid, 'doi']}"
        if rid in rr.index and rr.at[rid, "openalex_id"]:
            return f"openalex:{rr.at[rid, 'openalex_id']}"
        return f"record:{rid}"

    for leaf, fr in r2_frames.items():
        for rid, sub in fr.groupby("record_id"):
            trail.append({"leaf": leaf, "round": "2", "source_id": sid(rid, rec2), "record_id": rid,
                          "surface_names": " | ".join(sorted(set(sub.name))),
                          "match": "name" if sub.named.any() else "; ".join(sorted(set(sub.relation))),
                          "role": "studied" if (sub.role == "studied").any() else "mentioned",
                          "context": sub.context.iloc[0]})
    for leaf, sub0 in m[m.leaf != ""].groupby("leaf"):
        for rid, sub in sub0.groupby("record_id"):
            trail.append({"leaf": leaf, "round": "3" if is_round3 else "dry run (round-2 extraction)",
                          "source_id": sid(rid, rec), "record_id": rid,
                          "surface_names": " | ".join(sorted(set(sub.name))), "match": "; ".join(sorted(set(sub.how))),
                          "role": "studied" if (sub.role == "studied").any() else "mentioned",
                          "context": sub.context.iloc[0]})
    pd.DataFrame(trail).sort_values(["leaf", "round", "source_id"]).to_csv(out / "leaf_sources.csv", index=False)

    ev = pd.DataFrame(ev_rows)
    for c in ev.columns:
        if c.startswith("n_"):
            ev[c] = pd.to_numeric(ev[c], errors="coerce").astype("Int64")
    ev.to_csv(out / "leaf_evidence.csv", index=False)

    # 3. diagnostic clustering
    groups = []
    for leaf, sub in m[(m.leaf != "")].groupby("leaf"):
        e = evidence_sets(sub, rec, rare)
        if e["n_independent"] >= MIN_INDEPENDENT:
            v, mat = mean_vec([d for ds in sub.definitions for d in ds], store, rng)
            groups.append((leaf, "v3", v, mat))
    for i, r in enumerate(cand_rows):
        groups.append((r["leaf"], "candidate", cand_vecs[i], cand_mats[i]))
    X = np.array([g[2] for g in groups])
    h = diagnostic_clustering(X, [g[3] for g in groups], args.bootstrap, rng)
    v3_of = dict(zip(v3.leaf, zip(v3.family, v3.cluster)))
    both = [i for i, g in enumerate(groups) if g[1] == "v3"]
    diag = h["diagnostics"]
    diag["comparison_with_v3"] = {
        "v3_leaves_in_diagnostic": len(both),
        "ari_clusters": round(float(adjusted_rand_score([v3_of[groups[i][0]][1] for i in both], h["clusters"][both])), 3),
        "ari_families": round(float(adjusted_rand_score([v3_of[groups[i][0]][0] for i in both], h["families"][both])), 3),
        "nmi_clusters": round(float(normalized_mutual_info_score([v3_of[groups[i][0]][1] for i in both], h["clusters"][both])), 3),
        "nmi_families": round(float(normalized_mutual_info_score([v3_of[groups[i][0]][0] for i in both], h["families"][both])), 3),
        "silhouette_of_v3_clusters_same_vectors": round(float(silhouette_score(
            X[both], [v3_of[groups[i][0]][1] for i in both], metric="cosine")), 4),
        "silhouette_of_v3_families_same_vectors": round(float(silhouette_score(
            X[both], [v3_of[groups[i][0]][0] for i in both], metric="cosine")), 4),
        "silhouette_of_v3_clusters_leaf_definitions": round(float(silhouette_score(
            V3, [f"{a}/{b}" for a, b in zip(v3.family, v3.cluster)], metric="cosine")), 4)}
    diag["fit_floor_cosine_p05"] = round(fit_floor, 3)
    (out / "clustering_diagnostics.json").write_text(json.dumps(diag, indent=1, default=int))

    # report
    doc = ev[ev.status == "v3"].documentation.value_counts().to_dict()
    cat_only = ev[(ev.status == "v3") & (ev.documentation == "catalogue only")]
    undoc = ev[(ev.status == "v3") & (ev.documentation == "not documented")]
    cs = diag["comparison_with_v3"]
    try:
        src_txt = str(ext_stage.relative_to(ROOT))
    except ValueError:
        src_txt = str(ext_stage)
    lines = [
        f"# Taxonomy evidence and additions ({'round 3' if is_round3 else 'dry run on the round-2 extraction'})", "",
        f"Generated {now_iso()} by `src/taxonomy_review/16_bottom_up_taxonomy.py`. Extraction analysed: `{src_txt}`. "
        f"Adjudication: {adj_source}. The taxonomy v3 (241 leaves, 41 clusters, 11 families) is kept; this "
        "file documents its leaves and proposes additions. Labels of proposed new clusters are provisional.", "",
        "## Evidence per v3 leaf (leaf_evidence.csv)", "",
        "- Documentation class of the 241 leaves: " + "; ".join(f"{k}: {v}" for k, v in doc.items()) + ".",
        f"- Round 2 (review record, round 2's consolidation): {int((ev[ev.status == 'v3'].n_sources_round2 > 0).sum())} "
        f"leaves named by at least one included source, {int((ev[ev.status == 'v3'].n_independent_round2 >= 2).sum())} "
        "by at least two independent sources; by name or alias alone: "
        f"{int((ev[ev.status == 'v3'].n_sources_round2_named > 0).sum())} leaves.",
        ("- Round 3: " + f"{int((pd.to_numeric(ev[ev.status == 'v3'].n_sources_round3, errors='coerce') > 0).sum())} leaves named."
         if is_round3 else "- Round 3: pending (agent extraction). In this dry run the bottom-up name matching of the "
         f"round-2 extraction credits {int((ev[ev.status == 'v3'].n_sources_dryrun_name_or_standin_match > 0).sum())} leaves."),
        f"- Searched by name in round 3 (a generic or catalogue search term, or a snowball term, is a name of the "
        f"leaf): {int(ev[ev.status == 'v3'].searched_by_name_round3.astype(bool).sum())} of 241 leaves; the others can "
        "only be found through the generic terms or by snowballing (search_terms_round3 in leaf_evidence.csv).",
        f"- Catalogue only ({len(cat_only)}): " + ("; ".join(f"{r.leaf} ({r.catalogue_sources})" for r in cat_only.itertuples()) or "none") + ".",
        f"- Not documented in these sources or catalogues ({len(undoc)}): " + ("; ".join(undoc.leaf) or "none") +
        ". Catalogues itemised: the Wikipedia list (current revision, whose sections follow the task-by-flavour "
        "scheme of Dimara et al. 2020; August 2016 revision, the source of the Cognitive Bias Codex) and the "
        "round-2 catalogue list (terms.CATALOGUE_TERMS, which by construction left out the v2 leaves and records "
        "no per-entry source). The item lists of Dimara et al. (2020, 154 biases, in the paper's PDF) and Arnott "
        "(2006) are not itemised; check the leaves above against them by hand.", "",
        "## Additional leaves (new_leaf_candidates.csv, taxonomy_candidate.json)", "",
        f"- Names matching no leaf, not excluded, with at least {MIN_INDEPENDENT} independent included sources: "
        f"{len(cand)}; passing the automatic checks: {int((cand.auto_status == 'pass').sum()) if len(cand) else 0}; flagged "
        f"(probable synonym, sub-variant or round-2 rejection): {int((cand.auto_status == 'check').sum()) if len(cand) else 0}.",
        f"- Placed in taxonomy_candidate.json: {len(add)} (into existing clusters: "
        f"{int((~add.best_cluster.str.startswith('new_cluster_')).sum()) if len(add) else 0}; into proposed new clusters: "
        f"{int(add.best_cluster.str.startswith('new_cluster_').sum()) if len(add) else 0}, "
        f"{len(new_clusters)} cluster(s) of at least {MIN_CLUSTER} leaves). These are pending adjudication "
        "(synonym, sub-variant or umbrella of an existing leaf; near_duplicates_shortlist.csv).",
        f"- Existing-cluster fit: a candidate fits when its cosine to the cluster centroid is at least {fit_floor:.3f}, "
        "the 5th percentile of the existing leaves' fit to their own cluster (leave one out).", ""]
    if len(add):
        lines += ["| leaf | independent sources | cluster | family | flags |", "| --- | --- | --- | --- | --- |"]
        for r in add.sort_values("n_independent", ascending=False).itertuples(index=False):
            lines.append(f"| {r.candidate} | {r.n_independent} | {r.best_cluster} | {r.best_family} | {r.flags} |")
        lines.append("")
    for name, (fam, ls) in new_clusters.items():
        lines.append(f"- Proposed {name} in {fam}: {', '.join(ls)}")
    lines += ["", "## Diagnostic: bottom-up clustering against v3 (does not change the hierarchy)", "",
              f"- {diag['n_name_groups']} name groups with at least {MIN_INDEPENDENT} independent sources "
              f"({len(both)} of them v3 leaves); Ward clustering of definition embeddings ({MODEL}): "
              f"{diag['n_clusters']} clusters (silhouette {diag['silhouette_clusters']}), {diag['n_families']} families "
              f"(silhouette {diag['silhouette_families']}).",
              f"- Bootstrap ({diag['bootstrap_resamples']} resamples): ARI clusters {diag['bootstrap_ari_clusters'].get('mean')} "
              f"({diag['bootstrap_ari_clusters'].get('p05')} to {diag['bootstrap_ari_clusters'].get('p95')}), families "
              f"{diag['bootstrap_ari_families'].get('mean')}; unstable clusters (mean best Jaccard below 0.5): "
              f"{diag['clusters_unstable_jaccard_below_0_5']} of {diag['n_clusters']}.",
              f"- Agreement with v3 over the {cs['v3_leaves_in_diagnostic']} v3 leaves present: ARI clusters "
              f"{cs['ari_clusters']}, families {cs['ari_families']} (NMI {cs['nmi_clusters']} and {cs['nmi_families']}). "
              f"Silhouette of v3's own clusters in the same space: {cs['silhouette_of_v3_clusters_same_vectors']} "
              f"(families {cs['silhouette_of_v3_families_same_vectors']}); on the leaf definitions of "
              f"leaf_definitions.json: {cs['silhouette_of_v3_clusters_leaf_definitions']}.", "",
              "## Files", "",
              "leaf_evidence.csv, leaf_sources.csv (every included source credited to every leaf, per round, by "
              "DOI or OpenAlex id, with the name it used and how it was matched), new_leaf_candidates.csv (column decision), near_duplicates_shortlist.csv (column "
              "decision), unmatched_names.csv (every name that matches no leaf, with its nearest leaves; its columns "
              "are the adjudication file format: decision synonym or subvariant with leaf, umbrella, not_a_construct, "
              "add with cluster and family), taxonomy_candidate.json, clustering_diagnostics.json, "
              "definition_embeddings.npz.", ""]
    (out / "taxonomy_change_report.md").write_text("\n".join(lines))
    print(json.dumps({"documentation": doc, "candidates": len(cand), "candidates_pass": int((cand.auto_status == "pass").sum()) if len(cand) else 0,
                      "added_to_candidate_taxonomy": len(add), "new_clusters": len(new_clusters),
                      "diagnostic": {k: diag[k] for k in ("n_name_groups", "n_clusters", "n_families", "silhouette_clusters",
                                                          "bootstrap_ari_clusters", "bootstrap_ari_families")},
                      "comparison_with_v3": cs}, indent=1, default=int))


if __name__ == "__main__":
    main()
