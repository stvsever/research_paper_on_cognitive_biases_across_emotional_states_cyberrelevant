"""Fetch author labels for the studies in the benchmark (one-off metadata pass).

Table S9 names each contributing study. A single surname is ambiguous and is not
how a study is cited, so the byline is written the way it would be cited: two
authors joined by an ampersand, three or more abbreviated with "et al.". Crossref
supplies the author list; the result is cached in `data/study_authors.tsv` so the
table generator never needs the network.

Usage:  python3 src/meta_analysis/_fetch_author_labels.py
"""

from __future__ import annotations

import importlib.util
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

OUT = lib.DATA_DIR / "study_authors.tsv"


def _family(a: dict) -> str:
    n = (a.get("family") or a.get("name") or "").strip()
    return n.split()[-1] if n and " " in n and not a.get("family") else n


def fetch(doi: str) -> list[str]:
    # Generic client name, no contact address or mailto parameter (privacy rule in _lib.py).
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
    req = urllib.request.Request(url, headers={"User-Agent": lib.USER_AGENT})
    time.sleep(1.1)  # Crossref public pool: one request at a time, at most one per second
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                msg = json.loads(r.read().decode())["message"]
            return [_family(a) for a in msg.get("author", []) if _family(a)]
        except Exception:  # noqa: BLE001 - missing metadata is expected and non-fatal
            time.sleep(1.0 * (attempt + 1))
    return []


def label(authors: list[str], fallback: str) -> str:
    if len(authors) >= 3:
        return f"{authors[0]} et al."
    if len(authors) == 2:
        return f"{authors[0]} & {authors[1]}"
    if len(authors) == 1:
        return authors[0]
    return f"{fallback} et al." if fallback else ""


def main() -> None:
    df = pd.read_csv(lib.OUT / "06_extractions_validated.csv")
    keys = df[["record_id", "doi", "first_author", "year"]].drop_duplicates("doi")
    keys = keys[keys["doi"].astype(str).str.startswith("10.")]
    lists = [fetch(d) for d in keys["doi"].tolist()]  # sequential: public-pool concurrency is 1
    keys = keys.assign(
        n_authors=[len(a) for a in lists],
        authors_label=[label(a, f) for a, f in zip(lists, keys["first_author"])],
    )
    keys.to_csv(OUT, sep="\t", index=False)
    print(f"{(keys['n_authors'] > 0).sum()}/{len(keys)} resolved -> {OUT}")


if __name__ == "__main__":
    main()
