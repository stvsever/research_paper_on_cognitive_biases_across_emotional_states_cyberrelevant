"""Shared paths, HTTP session and text helpers for the second taxonomy review round.

Every request goes out with the generic User-Agent below and carries no personal name,
e-mail address or API key of the authors (OpenRouter excepted, where the key is read
inside Python and never printed, logged or written).
"""

from __future__ import annotations

import gzip
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import requests

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "src/review_stages/21_taxonomy_review_round2"
OUT = STAGE / "outputs"
RAW = OUT / "raw"
TAXONOMY_FILE = "src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json"
# The review started from the 200-leaf taxonomy of commit 9559451 (its input, v2). Its output (v3,
# written by 11_build_taxonomy_v3.py) replaced that file on 12 Dec 2026, so the input is read from
# git history (TAXONOMY_V2 = None) and the output path is the taxonomy file itself.
REVIEW_INPUT_REF = "9559451"
TAXONOMY_V2 = None
TAXONOMY_V3 = ROOT / TAXONOMY_FILE
ROOT_KEY = "cognitive_biases_in_cyber_relevant_contexts"

USER_AGENT = "cbias-taxonomy-review/1.0"

OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return s


def get_json(
    s: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    *,
    retries: int = 6,
    min_interval: float = 0.0,
    timeout: int = 60,
    method: str = "GET",
    data: Any = None,
    json_body: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """GET (or POST) with polite back-off on 429 and 5xx. Returns (json, headers)."""
    delay = 2.0
    for attempt in range(retries):
        if min_interval:
            time.sleep(min_interval)
        try:
            if method == "POST":
                r = s.post(url, params=params, data=data, json=json_body, timeout=timeout)
            else:
                r = s.get(url, params=params, timeout=timeout)
        except requests.RequestException:
            time.sleep(delay)
            delay = min(delay * 2, 60)
            continue
        if r.status_code == 200:
            try:
                return r.json(), dict(r.headers)
            except ValueError:
                return None, dict(r.headers)
        if r.status_code in (429, 500, 502, 503, 504):
            ra = r.headers.get("Retry-After")
            wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else delay
            time.sleep(min(wait, 120))
            delay = min(delay * 2, 90)
            continue
        # 4xx other than 429: not retryable
        return {"_error": r.status_code, "_text": r.text[:300]}, dict(r.headers)
    return None, {}


# ── Files ───────────────────────────────────────────────────────────────────────

def write_jsonl_gz(path: Path, rows: Iterable[dict]) -> int:
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl_gz(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ── Text normalisation ─────────────────────────────────────────────────────────

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def strip_markup(text: str | None) -> str:
    if not text:
        return ""
    text = _TAG.sub(" ", text)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return _WS.sub(" ", text).strip()


def ascii_fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def norm_title(title: str | None) -> str:
    """Normalised title for duplicate detection: folded, lower case, alphanumerics only."""
    if not title:
        return ""
    t = ascii_fold(strip_markup(title)).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return _WS.sub(" ", t).strip()


def norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    d = doi.strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    return d.strip()


def norm_text(text: str) -> str:
    """Lower-case, ASCII-folded text with hyphens, slashes and apostrophes turned into spaces."""
    t = ascii_fold(text or "").lower()
    t = t.replace("’", "'")
    t = re.sub(r"[-‐‑‒–—/]+", " ", t)
    t = re.sub(r"'s\b", "s", t)
    t = t.replace("'", "")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return _WS.sub(" ", t).strip()


def openalex_abstract(inv: dict[str, list[int]] | None) -> str:
    if not inv:
        return ""
    pos: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            pos.append((i, word))
    pos.sort()
    return " ".join(w for _, w in pos)


def load_taxonomy(path: Path | None = TAXONOMY_V2) -> dict:
    """The review input (v2, from git history) by default; a file when a path is given."""
    if path is None:
        import subprocess
        text = subprocess.run(["git", "-C", str(ROOT), "show", f"{REVIEW_INPUT_REF}:{TAXONOMY_FILE}"],
                              capture_output=True, text=True, check=True).stdout
        return json.loads(text)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def taxonomy_rows(tax: dict) -> list[dict]:
    rows = []
    for fam, clusters in tax[ROOT_KEY].items():
        for clu, leaves in clusters.items():
            for leaf in leaves:
                rows.append({"family": fam, "cluster": clu, "leaf": leaf})
    return rows


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
