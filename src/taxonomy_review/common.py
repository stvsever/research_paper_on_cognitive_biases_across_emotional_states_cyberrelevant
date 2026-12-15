"""Shared paths, HTTP session and text helpers for the taxonomy review rounds.

Every request goes out with the generic User-Agent below and carries no personal name,
e-mail address or API key of the authors (OpenRouter excepted, where the key is read
inside Python and never printed, logged or written).

Stage (output folder). Every script of src/taxonomy_review writes into one stage folder under
src/review_stages/. The default is round 2 (21_taxonomy_review_round2), so existing commands are
unchanged. Another round is selected with `--stage NAME` on the command line of any script (the
option is consumed here, before the script reads its own arguments) or with the environment
variable TAXREV_STAGE, e.g.

    .venv/bin/python src/taxonomy_review/08_screen.py --stage 24_taxonomy_review_round3

A round's design is read from ROUNDS: round 2 searched with the leaves of the v2 taxonomy; round 3
is bottom-up (no leaf seeding, 13 context blocks, agent extraction instead of paid LLM calls).
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import requests

ROOT = Path(__file__).resolve().parents[2]
STAGES_DIR = ROOT / "src/review_stages"
DEFAULT_STAGE = "21_taxonomy_review_round2"

# Design of each review round. Unknown stage names get the bottom-up design of round 3.
ROUNDS: dict[str, dict[str, Any]] = {
    "21_taxonomy_review_round2": {"round": 2, "design": "v2_seeded", "user_agent": "cbias-taxonomy-review/1.0",
                                  "run_dates": "2026-12-12"},
    "24_taxonomy_review_round3": {"round": 3, "design": "bottom_up", "user_agent": "cbias-taxonomy-review/2.0",
                                  "reuse_from": "21_taxonomy_review_round2", "reuse_run_date": "2026-12-12"},
}


def _stage_from_argv() -> str | None:
    """Consume `--stage NAME` or `--stage=NAME` from sys.argv (so that scripts with their own
    argument parsing never see it) and return NAME."""
    argv = sys.argv
    for i, a in enumerate(argv[1:], start=1):
        if a == "--stage" and i + 1 < len(argv):
            name = argv[i + 1]
            del argv[i:i + 2]
            return name
        if a.startswith("--stage="):
            del argv[i]
            return a.split("=", 1)[1]
    return None


STAGE_NAME = _stage_from_argv() or os.environ.get("TAXREV_STAGE") or DEFAULT_STAGE
STAGE = Path(STAGE_NAME) if os.path.isabs(STAGE_NAME) else STAGES_DIR / STAGE_NAME
STAGE_NAME = STAGE.name
ROUND_CFG: dict[str, Any] = ROUNDS.get(STAGE_NAME, {"round": 3, "design": "bottom_up",
                                                     "user_agent": "cbias-taxonomy-review/2.0"})
BOTTOM_UP = ROUND_CFG["design"] == "bottom_up"

# The one definition of cyber relevance of the bottom-up round (eligibility rule E3 and the protocol).
CONTEXT_NOTE = ("Human judgment and decision-making in digitally mediated environments where adversaries, "
                "platforms or automated systems can exploit or shape it: security and privacy behaviour; fraud "
                "and social engineering; information integrity and influence operations (misinformation, "
                "propaganda, coordinated inauthentic behaviour, foreign information manipulation and "
                "interference); online persuasion and choice architecture (advertising, dark patterns); and "
                "human-automation and human-AI interaction.")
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

USER_AGENT = ROUND_CFG["user_agent"]

OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)


def refuse_in_bottom_up(what: str) -> None:
    """Stop a round-2 step that must not run in a bottom-up round (paid LLM calls, or a write to
    the adopted taxonomy file)."""
    if BOTTOM_UP:
        raise SystemExit(f"{what} is not part of the bottom-up round ({STAGE_NAME}); nothing done.")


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
            # (connect, read) timeouts: a connection that dies silently (for example while the computer
            # sleeps) raises instead of hanging, and the request is retried.
            if method == "POST":
                r = s.post(url, params=params, data=data, json=json_body, timeout=(20, timeout))
            else:
                r = s.get(url, params=params, timeout=(20, timeout))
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
