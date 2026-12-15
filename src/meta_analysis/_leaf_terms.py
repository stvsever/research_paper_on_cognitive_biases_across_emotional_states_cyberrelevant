"""Leaf-level bias vocabulary for the recall layer of the search and for screening.

Reads the current taxonomy (`src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json`,
241 leaves in 11 families) and the term lists of the second taxonomy review
(`src/taxonomy_review/terms.py`: LEAF_ALIASES, CATALOGUE_TERMS, TRAIT_STATE_TERMS).
terms.py is parsed with `ast`, never imported or executed, so this module has no
side effects on the taxonomy-review stage.

Provides
--------
leaf_forms()        leaf -> surface forms (leaf phrase, standard aliases, plural variants)
catalogue_forms()   external catalogue terms that are not leaf forms (with plural variants)
leaf_blocks()       ordered blocks of 6 to 10 search terms covering every leaf and every
                    catalogue term, for the Boolean recall layer
screen_lexicon()    family -> normalised terms used by the screening matcher (leaf forms
                    under their taxonomy family; catalogue constructs under
                    `catalogue_constructs`; trait and state names are left out because
                    they do not name a bias outcome)
"""

from __future__ import annotations

import ast
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAXONOMY = ROOT / "src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json"
TERMS_PY = ROOT / "src/taxonomy_review/terms.py"
ROOT_KEY = "cognitive_biases_in_cyber_relevant_contexts"
CATALOGUE_FAMILY = "catalogue_constructs"

# A phrase in Europe PMC matches its exact token sequence only ("anchoring effect" does not
# match "anchoring effects"), so the recall layer adds the plural of the head noun.
_PLURAL = {"effect": "effects", "bias": "biases", "heuristic": "heuristics", "error": "errors",
           "fallacy": "fallacies", "illusion": "illusions", "gap": "gaps", "rule": "rules"}


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub("[-\u2010\u2011\u2012\u2013\u2014/]+", " ", s)
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=1)
def _terms_py() -> dict:
    """Literal values of the term lists in terms.py, read without executing the module."""
    tree = ast.parse(TERMS_PY.read_text())
    wanted = {"_LEAF_PHRASE_FIX", "LEAF_ALIASES", "CATALOGUE_TERMS", "TRAIT_STATE_TERMS"}
    out: dict = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name, value = getattr(node.targets[0], "id", None), node.value
        elif isinstance(node, ast.AnnAssign):
            name, value = getattr(node.target, "id", None), node.value
        else:
            continue
        if name not in wanted or value is None:
            continue
        if isinstance(value, ast.ListComp):  # CATALOGUE_TERMS = [(t, "...") for t in [...]]
            out[name] = [(t, "general_catalogue") for t in ast.literal_eval(value.generators[0].iter)]
        else:
            out[name] = ast.literal_eval(value)
    missing = wanted - set(out)
    if missing:
        raise RuntimeError(f"terms.py: could not read {sorted(missing)}")
    return out


@lru_cache(maxsize=1)
def taxonomy_leaves() -> list[tuple[str, str, str]]:
    """(family, cluster, leaf) in taxonomy order."""
    tax = json.loads(TAXONOMY.read_text())[ROOT_KEY]
    return [(fam, clu, leaf) for fam, clusters in tax.items()
            for clu, leaves in clusters.items() for leaf in leaves]


def _with_plurals(forms: list[str]) -> list[str]:
    out: list[str] = []
    for f in forms:
        out.append(f)
        words = f.split()
        if len(words) >= 2 and words[-1] in _PLURAL:
            out.append(" ".join(words[:-1] + [_PLURAL[words[-1]]]))
    seen, uniq = set(), []
    for f in out:
        if f and f not in seen:
            uniq.append(f)
            seen.add(f)
    return uniq


@lru_cache(maxsize=1)
def leaf_forms() -> dict[str, list[str]]:
    t = _terms_py()
    fix, aliases = t["_LEAF_PHRASE_FIX"], t["LEAF_ALIASES"]
    out: dict[str, list[str]] = {}
    for _fam, _clu, leaf in taxonomy_leaves():
        base = [_norm(fix.get(leaf, leaf.replace("_", " ")))] + [_norm(a) for a in aliases.get(leaf, [])]
        out[leaf] = _with_plurals(base)
    return out


@lru_cache(maxsize=1)
def catalogue_forms() -> list[str]:
    t = _terms_py()
    taken = {f for forms in leaf_forms().values() for f in forms}
    base = []
    for term, _cat in t["CATALOGUE_TERMS"]:
        f = _norm(term)
        if f and f not in taken and f not in base:
            base.append(f)
    return [f for f in _with_plurals(base) if f not in taken]


def trait_state_terms() -> set[str]:
    return {_norm(x) for x in _terms_py()["TRAIT_STATE_TERMS"]}


def _pack(units: list[tuple[str, list[str]]], lo: int = 6, hi: int = 10, target: int = 8):
    """Split the ordered forms of (label, forms) units into consecutive blocks whose sizes
    differ by at most one and all lie in lo..hi (the number of blocks is the total divided
    by the target size, rounded). A unit whose forms straddle a boundary is listed in
    both blocks."""
    seq: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, forms in units:
        for f in forms:
            if f not in seen:
                seq.append((label, f))
                seen.add(f)
    total = len(seq)
    if total == 0:
        return []
    n = max(1, round(total / target))
    while total / n > hi:
        n += 1
    while n > 1 and total / n < lo:
        n -= 1
    base, extra = divmod(total, n)
    blocks, i = [], 0
    for k in range(n):
        size = base + (1 if k < extra else 0)
        chunk = seq[i:i + size]
        i += size
        labels = list(dict.fromkeys(lab for lab, _ in chunk))
        blocks.append({"labels": labels, "terms": [f for _, f in chunk]})
    return blocks


@lru_cache(maxsize=1)
def leaf_blocks() -> list[dict]:
    """Search blocks: per family, the leaves in taxonomy order; then the catalogue terms."""
    lf = leaf_forms()
    blocks: list[dict] = []
    by_family: dict[str, list[tuple[str, list[str]]]] = {}
    for fam, _clu, leaf in taxonomy_leaves():
        by_family.setdefault(fam, []).append((leaf, lf[leaf]))
    for fam, units in by_family.items():
        for i, b in enumerate(_pack(units), 1):
            blocks.append({"block_id": f"leaf:{fam}:{i:02d}", "family": fam, **b})
    cat_units = [(f, [f]) for f in catalogue_forms()]
    for i, b in enumerate(_pack(cat_units), 1):
        blocks.append({"block_id": f"catalogue:{i:02d}", "family": CATALOGUE_FAMILY, **b})
    covered = {lab for b in blocks for lab in b["labels"]}
    missing = [leaf for _f, _c, leaf in taxonomy_leaves() if leaf not in covered]
    if missing:
        raise RuntimeError(f"leaf blocks miss leaves: {missing}")
    return blocks


SUPPLEMENT_DIR = Path(__file__).resolve().parent / "lexicons" / "leaf_supplements"


def supplement_entries() -> list[dict]:
    """Leaves added after the harvest of 15 December 2026, one JSON file per
    supplementary harvest (written by _supplementary_leaf_harvest.py): a list of
    {"leaf", "family", "label", "synonyms"}."""
    out: list[dict] = []
    if SUPPLEMENT_DIR.exists():
        for f in sorted(SUPPLEMENT_DIR.glob("*.json")):
            out += json.loads(f.read_text())
    return out


def supplement_forms(entry: dict) -> list[str]:
    base = [_norm(entry.get("label") or entry["leaf"].replace("_", " "))]
    base += [_norm(x) for x in entry.get("synonyms") or []]
    return _with_plurals([b for b in dict.fromkeys(base) if b])


@lru_cache(maxsize=1)
def screen_lexicon() -> dict[str, list[str]]:
    """family -> normalised terms for the screening matcher (space-normalised, no apostrophes)."""
    out: dict[str, list[str]] = {}
    lf = leaf_forms()
    for fam, _clu, leaf in taxonomy_leaves():
        out.setdefault(fam, [])
        for f in lf[leaf]:
            g = f.replace("'", "")
            if g not in out[fam]:
                out[fam].append(g)
    for e in supplement_entries():  # leaves added by a supplementary harvest
        fam = e.get("family") if e.get("family") in out else CATALOGUE_FAMILY
        out.setdefault(fam, [])
        for f in supplement_forms(e):
            g = f.replace("'", "")
            if g not in out[fam]:
                out[fam].append(g)
    ts = trait_state_terms()
    out.setdefault(CATALOGUE_FAMILY, [])
    out[CATALOGUE_FAMILY] = out[CATALOGUE_FAMILY] + [f.replace("'", "") for f in catalogue_forms()
                             if f not in ts and not any(f == p or f.startswith(p + " ") for p in ts)]
    return out


if __name__ == "__main__":
    lf = leaf_forms()
    print(f"leaves: {len(lf)} | leaf forms: {sum(len(v) for v in lf.values())} | "
          f"catalogue forms: {len(catalogue_forms())}")
    bl = leaf_blocks()
    sizes = [len(b["terms"]) for b in bl]
    print(f"blocks: {len(bl)} (min {min(sizes)}, max {max(sizes)} terms)")
    for b in bl[:3] + bl[-2:]:
        print(b["block_id"], b["terms"])
