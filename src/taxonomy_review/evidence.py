"""Source identifiers and source independence, shared by stages 10 to 12."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from common import norm_text

CYBER_CONTEXTS = {"security", "privacy", "misinformation", "fraud_scam", "human_automation"}


def source_id(rec: pd.DataFrame, rid: str) -> str:
    """Real identifier of a harvested record: its DOI, else its OpenAlex work ID."""
    r = rec.loc[rid]
    if r["doi"]:
        return f"doi:{r['doi']}"
    if r["openalex_id"]:
        return f"openalex:{r['openalex_id']}"
    return f"record:{rid}"


def rare_author_tokens(rec: pd.DataFrame, rids: set[str]) -> set[str]:
    """Author-name tokens of three or more letters found in at most 0.3% of the given records."""
    df = Counter()
    for rid in rids:
        df.update(set(norm_text(str(rec.loc[rid, "authors"])).split()))
    limit = max(2, int(0.003 * len(rids)))
    return {t for t, k in df.items() if len(t) >= 3 and k <= limit}


def independent_count(rids: list[str], rec: pd.DataFrame, rare: set[str]) -> tuple[int, list[str]]:
    """Greedy set of pairwise-independent records. Two records are dependent when they share an
    OpenAlex author ID, or (when either lacks IDs) a rare author-name token."""
    keys = {}
    for rid in rids:
        r = rec.loc[rid]
        ids = {a for a in str(r["author_ids"]).split("; ") if a}
        toks = {t for t in norm_text(str(r["authors"])).split() if t in rare}
        keys[rid] = (ids, toks)
    chosen: list[str] = []
    for rid in sorted(rids, key=lambda x: (-len(keys[x][0]), x)):
        ids, toks = keys[rid]
        clash = False
        for c in chosen:
            cid, ctok = keys[c]
            if (ids and cid and ids & cid) or ((not ids or not cid) and toks & ctok):
                clash = True
                break
        if not clash:
            chosen.append(rid)
    return len(chosen), chosen
