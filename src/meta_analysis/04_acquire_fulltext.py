"""Stage 18.4 - Open-access full-text acquisition for every screened-in record.

Effect extraction reads the report body, not the abstract: an abstract almost
never carries the statistic, the sample size and the direction of the focal
contrast at once. Every record that passed title/abstract screening is therefore
sent through four open-access routes in order of text quality; the first route
that returns a usable body wins:

  1. europepmc_xml   Europe PMC full-text XML (PMC open-access subset and author
                     manuscripts; cleanest structure)
  2. pmc_efetch      the same article from PubMed Central through NCBI efetch
                     (no e-mail parameter, tool name only, at most 3 requests/s)
  3. openalex_pdf    OpenAlex single-work look-up by DOI (free, no search credits),
                     then the PDF of its best open-access location or of another
                     open-access location, converted with pdftotext
  4. openalex_html   the landing page of an open-access location, when it serves
                     the article body as HTML

The PMCID of a record without one is taken from the same OpenAlex look-up, so the
run needs no Europe PMC search calls. Records are processed in codability order
(the abstract-level part of the Stage 18.5 codability score), so the reports most
likely to yield a codable contrast are fetched first. The run is resumable:
bodies are cached under `_fulltext_cache/<record_id>.txt` and every attempt is
appended to `04_fulltext_attempts.jsonl`; a restarted run skips what is done.

Downloaded files are treated as untrusted data: a PDF is written into its own new
temporary directory, converted by pdftotext (paths passed as arguments, no
shell), and deleted; nothing from a download is executed.

Outputs
-------
04_fulltext_pool.parquet      the included pool in processing order
04_fulltext_attempts.jsonl    one line per attempt (append-only, resumable)
04_fulltext_provenance.csv    final status per record, with the route and the
                              routes tried
04_fulltext_missing.csv       included records without obtainable full text
04_fulltext_summary.json      counts by route and by codability band

Usage:  python3 src/meta_analysis/04_acquire_fulltext.py [--workers 24] [--limit N] [--retry-failed]
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as htmlmod
import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urlparse

import pandas as pd
import requests

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ma_lib", _HERE / "_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)
_spec5 = importlib.util.spec_from_file_location("ma_packets", _HERE / "05_build_evidence_packets.py")
packets5 = importlib.util.module_from_spec(_spec5)
_spec5.loader.exec_module(packets5)

EPMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
OPENALEX_WORK = "https://api.openalex.org/works/doi:{doi}"
OPENALEX_SELECT = "id,doi,ids,open_access,best_oa_location,locations"

CACHE = lib.OUT / "_fulltext_cache"
CACHE.mkdir(parents=True, exist_ok=True)
PDF_TMP = CACHE / "_pdf_tmp"
ATTEMPTS = lib.OUT / "04_fulltext_attempts.jsonl"

MIN_CHARS = 4000          # XML routes: below this the body is a stub or an abstract
MAX_PDF_BYTES = 60_000_000
MAX_CHARS = 900_000

PREV_PROVENANCE = lib.OUT / "04_fulltext_provenance.csv"
TRANSIENT = re.compile(r"Timeout|ConnectionError|ChunkedEncodingError|http_5\d\d|http_429|skipped_service_slow|skipped_busy|"
                       r"gave_up|openalex:paused|error:")


# ── HTTP plumbing and politeness ──────────────────────────────────────────────

def _session(pool: int) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": lib.USER_AGENT})
    ad = requests.adapters.HTTPAdapter(pool_connections=pool, pool_maxsize=pool * 2, max_retries=0)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


SESSION = _session(64)


class RateLimiter:
    """At most `per_sec` request starts per second across all threads."""

    def __init__(self, per_sec: float):
        self.interval = 1.0 / per_sec
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        if t > now:
            time.sleep(t - now)


NCBI_RATE = RateLimiter(2.5)       # NCBI without an API key: 3 requests/s
OPENALEX_RATE = RateLimiter(4.5)   # single-work look-ups: at most ~5 requests/s
EPMC_SLOTS = threading.Semaphore(16)


class Breaker:
    """Skips Europe PMC while it is answering slowly or with errors, so that the same
    PubMed Central XML comes through route 2 (efetch) instead; routes 3 and 4 still
    run, and requests are let through again after the cool-down. Skipped records are
    retried by the --retry-transient pass."""

    def __init__(self, window: int = 12, bad_needed: int = 6, slow_s: float = 15.0, cooldown_s: float = 600.0):
        self.events: deque[bool] = deque(maxlen=window)
        self.bad_needed, self.slow_s, self.cooldown_s = bad_needed, slow_s, cooldown_s
        self.open_until = 0.0
        self.lock = threading.Lock()
        self.n_opened = 0

    def allow(self) -> bool:
        with self.lock:
            return time.monotonic() >= self.open_until

    def record(self, ok: bool, seconds: float) -> None:
        with self.lock:
            self.events.append((not ok) or seconds > self.slow_s)
            if len(self.events) == self.events.maxlen and sum(self.events) >= self.bad_needed:
                self.open_until = time.monotonic() + self.cooldown_s
                self.events.clear()
                self.n_opened += 1


EPMC_BREAKER = Breaker()


class OpenAlexGuard:
    """Stops the OpenAlex route if a look-up is ever charged credits (single-work
    look-ups are free; search and filter pages are not and are never sent here), and
    pauses it on repeated 429 responses."""

    def __init__(self):
        self.disabled_reason = ""
        self.pause_until = 0.0
        self.n_429 = 0
        self.n_calls = 0
        self.lock = threading.Lock()

    def ok(self) -> bool:
        with self.lock:
            return not self.disabled_reason and time.monotonic() >= self.pause_until

    def note(self, r: requests.Response) -> None:
        with self.lock:
            self.n_calls += 1
            used = r.headers.get("x-ratelimit-credits-used")
            try:
                if used is not None and float(used) > 0:
                    self.disabled_reason = f"credits charged on a single-work look-up ({used})"
            except ValueError:
                pass
            if r.status_code == 429:
                self.n_429 += 1
                if self.n_429 >= 5:
                    self.pause_until = time.monotonic() + 300.0
                    self.n_429 = 0
            else:
                self.n_429 = 0


OA_GUARD = OpenAlexGuard()

_HOST_LOCKS: dict[str, threading.Semaphore] = defaultdict(lambda: threading.Semaphore(2))
_HOST_LAST: dict[str, float] = defaultdict(float)
_HOST_META = threading.Lock()
HOST_MIN_INTERVAL = 1.0
SKIP_HOSTS = ("researchgate.net", "academia.edu")


def _host_wait(host: str) -> threading.Semaphore:
    with _HOST_META:
        sem = _HOST_LOCKS[host]
    sem.acquire()
    with _HOST_META:
        gap = HOST_MIN_INTERVAL - (time.monotonic() - _HOST_LAST[host])
        _HOST_LAST[host] = time.monotonic() + max(gap, 0.0)
    if gap > 0:
        time.sleep(gap)
    return sem


# ── Text extraction ───────────────────────────────────────────────────────────

_TAG = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"[ \t\r\f\v   ]+")

_XML_DROP = ("ref-list", "back", "journal-meta", "article-categories", "contrib-group", "aff",
             "author-notes", "permissions", "funding-group", "custom-meta-group", "history",
             "pub-date", "article-id", "self-uri", "counts", "processing-meta", "kwd-group",
             "pub-history", "related-article", "supplementary-material")


def _lines(txt: str) -> str:
    """Collapse spaces inside lines and runs of blank lines; keep the line structure
    (agents read the cached text line by line)."""
    out, blank = [], 0
    for ln in txt.split("\n"):
        ln = _SPACES.sub(" ", ln).strip()
        if not ln:
            blank += 1
            if blank == 1 and out:
                out.append("")
            continue
        blank = 0
        out.append(ln)
    return "\n".join(out).strip()


def clean_xml(xml: str) -> str:
    """JATS XML to text: paragraphs and titles on their own lines, table rows on one
    line with ' | ' between cells, reference list and metadata dropped."""
    for tag in _XML_DROP:
        xml = re.sub(rf"<{tag}[\s>].*?</{tag}>", " ", xml, flags=re.S | re.I)
    xml = re.sub(r"</(td|th)>", " | ", xml, flags=re.I)
    xml = re.sub(r"</tr>", "\n", xml, flags=re.I)
    xml = re.sub(r"</(p|sec|title|article-title|abstract|caption|table-wrap|fig|label|list-item|"
                 r"disp-formula|table-wrap-foot|fn|boxed-text|def-item)>", "\n\n", xml, flags=re.I)
    xml = re.sub(r"<(break|br)\s*/?>", "\n", xml, flags=re.I)
    txt = htmlmod.unescape(_TAG.sub(" ", xml))
    return _lines(txt)


def clean_html(page: str) -> str:
    page = re.sub(r"<(script|style|nav|footer|header|aside|form|noscript|svg|button|select|iframe)[^>]*>.*?"
                  r"</\1>", " ", page, flags=re.S | re.I)
    page = re.sub(r"<!--.*?-->", " ", page, flags=re.S)
    page = re.sub(r"</(td|th)>", " | ", page, flags=re.I)
    page = re.sub(r"</(p|div|h[1-6]|li|tr|section|article|table|figcaption|caption|dd|dt|blockquote)>",
                  "\n", page, flags=re.I)
    page = re.sub(r"<(br|hr)\s*/?>", "\n", page, flags=re.I)
    txt = htmlmod.unescape(_TAG.sub(" ", page))
    return _lines(txt)


def has_body(xml: str) -> bool:
    return bool(re.search(r"<body[\s>]", xml[:3_000_000]))


_ART_WORDS = re.compile(r"\b(participants|method|methods|procedure|results|discussion|experiment|"
                        r"study|sample|analysis|condition|conditions)\b", re.I)


def looks_like_fulltext(txt: str, kind: str) -> bool:
    """A PDF or landing page counts as a report body only when it is long enough and
    carries the vocabulary of a method and results section, so that abstract pages,
    cookie walls and reference lists are not cached as full texts."""
    n = len(txt)
    if n < (6000 if kind == "pdf" else 10000):
        return False
    low = txt.lower()
    if not re.search(r"\b(method|methods|methodology|procedure|participants)\b", low):
        return False
    if not re.search(r"\b(results?|findings|discussion)\b", low):
        return False
    return len(_ART_WORDS.findall(txt)) >= (8 if kind == "pdf" else 12)


def pdf_to_text(blob: bytes) -> str:
    """Write the PDF into its own new temporary directory, convert it with pdftotext
    (arguments only, no shell, time-limited), and remove the directory."""
    PDF_TMP.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=PDF_TMP))
    try:
        src, dst = d / "in.pdf", d / "out.txt"
        src.write_bytes(blob)
        subprocess.run(["pdftotext", "-enc", "UTF-8", "-l", "80", str(src), str(dst)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=150, check=False)
        if not dst.exists():
            return ""
        pages = dst.read_text(encoding="utf-8", errors="replace").split("\f")
        # Page markers let the extraction agent cite where a statistic was read.
        txt = "\n\n".join(f"[page {i}]\n{p}" for i, p in enumerate(pages, 1) if p.strip())
        return _lines(txt)
    except (subprocess.TimeoutExpired, OSError):
        return ""
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ── Routes ────────────────────────────────────────────────────────────────────

def route_epmc_xml(pmcid: str, notes: list[str]) -> str:
    legacy = CACHE / f"{pmcid}.txt"
    if legacy.exists():
        txt = legacy.read_text(errors="replace")
        if len(txt) >= MIN_CHARS:
            notes.append("europepmc_xml:legacy_cache")
            return txt
    if not EPMC_BREAKER.allow():
        notes.append("europepmc_xml:skipped_service_slow")
        return ""
    # Europe PMC answers with high latency under load; when all its slots are busy the
    # record goes straight to efetch, which serves the same PubMed Central XML, so both
    # services stay busy and no worker idles waiting for a Europe PMC slot.
    if not EPMC_SLOTS.acquire(blocking=False):
        notes.append("europepmc_xml:skipped_busy")
        return ""
    t0 = time.monotonic()
    ok = False
    try:
        try:
            r = SESSION.get(EPMC_FULLTEXT.format(pmcid=pmcid), timeout=(15, 90))
        finally:
            EPMC_SLOTS.release()
        ok = r.status_code in (200, 404)
        if r.status_code != 200:
            notes.append(f"europepmc_xml:http_{r.status_code}")
            return ""
        if not has_body(r.text):
            notes.append("europepmc_xml:no_body")
            return ""
        txt = clean_xml(r.text)
        notes.append(f"europepmc_xml:{len(txt)}")
        return txt
    except requests.RequestException as e:
        notes.append(f"europepmc_xml:{type(e).__name__}")
        return ""
    finally:
        EPMC_BREAKER.record(ok, time.monotonic() - t0)


def route_pmc_efetch(pmcid: str, notes: list[str]) -> str:
    for attempt in range(3):
        NCBI_RATE.wait()
        try:
            r = SESSION.get(EFETCH, params={"db": "pmc", "id": pmcid.replace("PMC", ""), "rettype": "xml",
                                            "tool": "cbias-meta-analysis"}, timeout=(15, 90))
        except requests.RequestException as e:
            notes.append(f"pmc_efetch:{type(e).__name__}")
            time.sleep(2.0 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3.0 * (attempt + 1))
            continue
        if r.status_code != 200:
            notes.append(f"pmc_efetch:http_{r.status_code}")
            return ""
        if not has_body(r.text):
            notes.append("pmc_efetch:no_body")
            return ""
        txt = clean_xml(r.text)
        notes.append(f"pmc_efetch:{len(txt)}")
        return txt
    notes.append("pmc_efetch:gave_up")
    return ""


def openalex_lookup(doi: str, notes: list[str]) -> dict | None:
    """Single-work look-up by DOI. These requests are free; the guard stops the route
    if that ever changes."""
    if not OA_GUARD.ok():
        notes.append("openalex:paused" if not OA_GUARD.disabled_reason else "openalex:disabled")
        return None
    url = OPENALEX_WORK.format(doi=quote(doi, safe="/"))
    for attempt in range(3):
        OPENALEX_RATE.wait()
        try:
            r = SESSION.get(url, params={"select": OPENALEX_SELECT}, timeout=(10, 40),
                            headers={"Accept": "application/json"})
        except requests.RequestException as e:
            notes.append(f"openalex:{type(e).__name__}")
            time.sleep(2.0 * (attempt + 1))
            continue
        OA_GUARD.note(r)
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                notes.append("openalex:bad_json")
                return None
        if r.status_code == 404:
            notes.append("openalex:not_found")
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3.0 * (attempt + 1))
            continue
        notes.append(f"openalex:http_{r.status_code}")
        return None
    notes.append("openalex:gave_up")
    return None


def oa_candidates(work: dict) -> tuple[list[str], list[str]]:
    """PDF and landing-page URLs of the open-access locations, best location first."""
    locs = [work.get("best_oa_location")] + list(work.get("locations") or [])
    pdfs, pages = [], []
    for loc in locs:
        if not isinstance(loc, dict) or not loc.get("is_oa"):
            continue
        for key, bucket in (("pdf_url", pdfs), ("landing_page_url", pages)):
            u = loc.get(key)
            if u and u.startswith("http") and u not in bucket and not any(h in u for h in SKIP_HOSTS):
                bucket.append(u)
    return pdfs[:4], pages[:3]


_META_PDF = re.compile(r"<meta[^>]+name=[\"']citation_pdf_url[\"'][^>]*content=[\"']([^\"']+)[\"']"
                       r"|<meta[^>]+content=[\"']([^\"']+)[\"'][^>]*name=[\"']citation_pdf_url[\"']", re.I)


def fetch_url(url: str, want: str, notes: list[str]) -> tuple[str, str]:
    """(body text or '', the page's citation_pdf_url or ''). Landing pages of
    open-access locations often declare the article PDF in a citation_pdf_url meta
    tag; the caller tries that link as a PDF (after this host slot is released)."""
    host = urlparse(url).netloc.lower()
    sem = _host_wait(host)
    try:
        accept = ("application/pdf,*/*;q=0.8" if want == "pdf"
                  else "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5")
        with SESSION.get(url, timeout=(15, 60), allow_redirects=True, stream=True,
                         headers={"Accept": accept}) as r:
            if r.status_code != 200:
                notes.append(f"{want}:{host}:http_{r.status_code}")
                return "", ""
            ctype = (r.headers.get("Content-Type") or "").lower()
            final_url = r.url
            blob = bytearray()
            for chunk in r.iter_content(65536):
                blob += chunk
                if len(blob) > MAX_PDF_BYTES:
                    notes.append(f"{want}:{host}:too_large")
                    return "", ""
        blob = bytes(blob)
        alt = ""
        if blob[:5] == b"%PDF-":
            txt, kind = pdf_to_text(blob), "pdf"
        elif "html" in ctype or "xml" in ctype or blob[:200].lstrip().lower().startswith((b"<!doctype", b"<html")):
            page = blob.decode("utf-8", errors="replace")
            m = _META_PDF.search(page[:300_000])
            if m:
                alt = htmlmod.unescape(m.group(1) or m.group(2) or "").strip()
                if alt.startswith("/"):
                    pu = urlparse(final_url)
                    alt = f"{pu.scheme}://{pu.netloc}{alt}"
                if not alt.startswith("http") or alt == url:
                    alt = ""
            if want == "pdf":
                notes.append(f"pdf:{host}:html_instead" + ("+citation_pdf_url" if alt else ""))
                return "", alt
            txt, kind = clean_html(page), "html"
        else:
            notes.append(f"{want}:{host}:ctype_{ctype[:20] or 'none'}")
            return "", ""
        if looks_like_fulltext(txt, kind):
            notes.append(f"{want}:{host}:{len(txt)}")
            return txt, ""
        notes.append(f"{want}:{host}:not_a_body_{len(txt)}" + ("+citation_pdf_url" if alt else ""))
        return "", alt
    except requests.RequestException as e:
        notes.append(f"{want}:{host}:{type(e).__name__}")
        return "", ""
    finally:
        sem.release()


def _norm_pmcid(x) -> str:
    m = re.search(r"PMC\d+", str(x or ""))
    return m.group(0) if m else ""


def acquire(row: dict) -> dict:
    """Try every route in quality order; return the provenance of the first success."""
    rid = row["record_id"]
    doi = str(row.get("doi") or "").strip().lower()
    pmcid = _norm_pmcid(row.get("pmcid"))
    notes: list[str] = []
    base = {"record_id": rid, "doi": doi, "pmcid": pmcid, "rank": row.get("rank"),
            "codability_pre": row.get("codability_pre")}
    cached = CACHE / f"{rid}.txt"
    if cached.exists() and cached.stat().st_size >= MIN_CHARS:
        return {**base, "route": "cache", "n_chars": cached.stat().st_size, "ok": True, "routes_tried": "cache"}

    work = None
    txt, route, src_url = "", "", ""
    if not pmcid and doi:
        work = openalex_lookup(doi, notes)
        if work:
            pmcid = _norm_pmcid((work.get("ids") or {}).get("pmcid"))
            if not pmcid:  # a PMC or Europe PMC location also identifies the PMC record
                for loc in [work.get("best_oa_location")] + list(work.get("locations") or []):
                    if isinstance(loc, dict):
                        for key in ("landing_page_url", "pdf_url"):
                            u = str(loc.get(key) or "")
                            if "ncbi.nlm.nih.gov" in u or "europepmc.org" in u:
                                pmcid = pmcid or _norm_pmcid(u)
            if pmcid:
                notes.append(f"openalex:pmcid={pmcid}")
    if pmcid:
        txt = route_epmc_xml(pmcid, notes)
        route = "europepmc_xml" if len(txt) >= MIN_CHARS else ""
        if not route:
            txt = route_pmc_efetch(pmcid, notes)
            route = "pmc_efetch" if len(txt) >= MIN_CHARS else ""
    if not route and doi:
        if work is None:
            work = openalex_lookup(doi, notes)
        if work:
            pdfs, pages = oa_candidates(work)
            if not pdfs and not pages:
                notes.append(f"openalex:no_oa_location({(work.get('open_access') or {}).get('oa_status', '')})")
            tried: set[str] = set()
            declared: list[str] = []  # citation_pdf_url links declared by the OA pages
            for u in pdfs:
                tried.add(u)
                t, alt = fetch_url(u, "pdf", notes)
                if t:
                    txt, route, src_url = t, "openalex_pdf", u
                    break
                if alt and alt not in tried and alt not in pdfs and alt not in declared:
                    declared.append(alt)
            if not route:
                for u in pages:
                    tried.add(u)
                    t, alt = fetch_url(u, "html", notes)
                    if t:
                        txt, route, src_url = t, "openalex_html", u
                        break
                    if alt and alt not in tried and alt not in pdfs and alt not in declared:
                        declared.append(alt)
            if not route:
                for u in declared[:2]:
                    tried.add(u)
                    t, _alt = fetch_url(u, "pdf", notes)
                    if t:
                        txt, route, src_url = t, "openalex_pdf", u
                        notes.append("pdf:via_citation_pdf_url")
                        break
    if not doi and not pmcid:
        notes.append("no_identifier")

    oa_status = ((work or {}).get("open_access") or {}).get("oa_status", "") if work else ""
    out = {**base, "pmcid": pmcid, "routes_tried": ";".join(notes)[:2000], "oa_status": oa_status,
           "source_url": src_url}
    if route:
        tmp = cached.with_suffix(".tmp")
        tmp.write_text(txt[:MAX_CHARS])
        tmp.replace(cached)  # atomic: an interrupted run never leaves a truncated body
        return {**out, "route": route, "n_chars": len(txt), "ok": True}
    return {**out, "route": "none", "n_chars": 0, "ok": False}


# ── Pool and ordering ─────────────────────────────────────────────────────────

def codability_pre(abstract: str, core: int, score: float) -> float:
    """The abstract-level part of the Stage 18.5 codability score (everything except
    the full-text term), used to fetch the most codable reports first."""
    cands = packets5.rank_sentences(abstract or "", 6)
    types = {s["type"] for c in cands for s in c["stats"]}
    n_focal = sum(1 for c in cands if packets5.OUTCOME_RE.search(c["sentence"])
                  and packets5.EMOTION_RE.search(c["sentence"]))
    ev = packets5.sample_evidence("", abstract or "")
    return float(2.5 * bool(types & {"d", "g", "eta2p", "r", "or", "beta"})
                 + 1.5 * bool(types & {"f", "t"})
                 + 1.2 * min(n_focal, 4)
                 + 1.0 * bool(ev["n_candidates"])
                 + 0.9 * bool(ev["design_markers"])
                 + 0.8 * min(int(core or 0), 3)
                 + 0.04 * float(score or 0.0))


def build_pool(df: pd.DataFrame) -> pd.DataFrame:
    pool = df[df["screen_decision"] == "include"].copy()
    pool["codability_pre"] = [codability_pre(a, c, s) for a, c, s in
                              zip(pool["abstract"], pool["n_core_paradigm"], pool["score"])]
    pool = pool.sort_values(["codability_pre", "score"], ascending=[False, False]).reset_index(drop=True)
    pool["rank"] = range(1, len(pool) + 1)
    return pool


def band(x: float) -> str:
    """Bands of the abstract-level codability (pool quantiles in December 2026: median
    0.6, 75th percentile 1.5, 90th 2.4)."""
    if x >= 2.5:
        return "A (>=2.5)"
    if x >= 1.5:
        return "B (1.5-2.5)"
    if x >= 0.5:
        return "C (0.5-1.5)"
    return "D (<0.5)"


def load_attempts() -> dict[str, dict]:
    last: dict[str, dict] = {}
    if ATTEMPTS.exists():
        with open(ATTEMPTS) as fh:
            for ln in fh:
                try:
                    a = json.loads(ln)
                    last[a["record_id"]] = a
                except (ValueError, KeyError):
                    continue
    return last


def write_outputs(pool: pd.DataFrame, final: dict[str, dict], started: float, settings: dict,
                  previous_routes: dict[str, str], done: bool) -> dict:
    rows = []
    for r in pool.itertuples():
        a = final.get(r.record_id)
        cached = CACHE / f"{r.record_id}.txt"
        has = cached.exists() and cached.stat().st_size >= MIN_CHARS
        route = (a or {}).get("route", "not_attempted")
        if route == "cache":
            route = "cache:" + previous_routes.get(r.record_id, "previous_run")
        rows.append({
            "record_id": r.record_id, "rank": r.rank, "codability_pre": round(r.codability_pre, 3),
            "band": band(r.codability_pre), "doi": r.doi, "pmcid": (a or {}).get("pmcid", r.pmcid),
            "route": route, "ok": bool(has), "n_chars": cached.stat().st_size if has else 0,
            "oa_status": (a or {}).get("oa_status", ""), "source_url": (a or {}).get("source_url", ""),
            "routes_tried": (a or {}).get("routes_tried", ""),
        })
    pv = pd.DataFrame(rows)
    pv.to_csv(lib.OUT / "04_fulltext_provenance.csv", index=False)
    attempted = pv[pv["route"] != "not_attempted"]
    miss = pool.drop(columns=["oa_status", "pmcid"], errors="ignore").merge(
        attempted.loc[~attempted["ok"], ["record_id", "pmcid", "routes_tried", "oa_status"]], on="record_id")
    miss[["record_id", "doi", "pmcid", "title", "year", "first_author", "rank", "codability_pre",
          "oa_status", "routes_tried"]].to_csv(lib.OUT / "04_fulltext_missing.csv", index=False)

    def _route_family(x: str) -> str:
        return x.split(":", 1)[1] if x.startswith("cache:") else x

    ok = attempted[attempted["ok"]]
    summary = {
        "run_finished": done,
        "updated": dt.datetime.now().isoformat(timespec="seconds"),
        "settings": settings,
        "n_pool": int(len(pv)),
        "n_attempted": int(len(attempted)),
        "n_retrieved": int(attempted["ok"].sum()),
        "retrieval_rate": float(attempted["ok"].mean()) if len(attempted) else None,
        "n_without_fulltext": int((~attempted["ok"]).sum()),
        "by_route": ok["route"].value_counts().to_dict(),
        "by_route_original": ok["route"].map(_route_family).value_counts().to_dict(),
        "by_band": {b: {"n": int(len(g)), "attempted": int((g["route"] != "not_attempted").sum()),
                        "retrieved": int(g["ok"].sum())}
                    for b, g in pv.groupby("band")},
        "median_chars": float(ok["n_chars"].median()) if len(ok) else 0.0,
        "europepmc_breaker_openings": EPMC_BREAKER.n_opened,
        "openalex_lookups_this_run": OA_GUARD.n_calls,
        "openalex_disabled_reason": OA_GUARD.disabled_reason,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    lib.save_json(summary, "04_fulltext_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="0 = the whole included pool")
    ap.add_argument("--retry-failed", action="store_true", help="retry records whose last attempt failed")
    ap.add_argument("--retry-transient", action="store_true",
                    help="retry failed records whose failure was transient (timeouts, 5xx, 429, a paused "
                         "or skipped service)")
    ap.add_argument("--retry-pattern", default="",
                    help="retry failed records whose routes_tried matches this regular expression (for example a "
                         "host that blocked automated requests during the first pass)")
    ap.add_argument("--checkpoint-every", type=int, default=250)
    args = ap.parse_args()

    if shutil.which("pdftotext") is None:
        raise SystemExit("pdftotext (poppler) is required for the PDF route")
    PDF_TMP.mkdir(parents=True, exist_ok=True)
    for stale in PDF_TMP.iterdir():  # leftovers of an interrupted run
        shutil.rmtree(stale, ignore_errors=True)

    df = pd.read_parquet(lib.OUT / "03_records_screened.parquet")
    pool = build_pool(df)
    if args.limit:
        pool = pool.head(args.limit)
    pool[["record_id", "doi", "pmcid", "pmid", "title", "year", "rank", "codability_pre", "score"]].to_parquet(
        lib.OUT / "04_fulltext_pool.parquet", index=False)

    # The August provenance (no routes_tried column) is kept as the previous run, so
    # bodies cached then keep their original route in the new provenance.
    previous_routes: dict[str, str] = {}
    prev_csv = lib.OUT / "04_fulltext_provenance_previous.csv"
    if not prev_csv.exists() and PREV_PROVENANCE.exists():
        prev = pd.read_csv(PREV_PROVENANCE)
        if "routes_tried" not in prev.columns:
            prev.to_csv(prev_csv, index=False)
    if prev_csv.exists():
        prev = pd.read_csv(prev_csv)
        previous_routes = dict(zip(prev["record_id"], prev["route"].astype(str)))

    attempts = load_attempts()
    todo = []
    for r in pool.to_dict("records"):
        cached = CACHE / f"{r['record_id']}.txt"
        a = attempts.get(r["record_id"])
        if cached.exists() and cached.stat().st_size >= MIN_CHARS:
            if not a or not a.get("ok"):
                attempts[r["record_id"]] = {"record_id": r["record_id"], "route": "cache", "ok": True,
                                            "pmcid": _norm_pmcid(r.get("pmcid")), "doi": r.get("doi")}
            continue
        if a and not a.get("ok") and not args.retry_failed:
            tried = str(a.get("routes_tried", ""))
            if not ((args.retry_transient and TRANSIENT.search(tried))
                    or (args.retry_pattern and re.search(args.retry_pattern, tried))):
                continue
        todo.append(r)

    settings = {"workers": args.workers, "limit": args.limit, "retry_failed": args.retry_failed,
                "retry_transient": args.retry_transient, "retry_pattern": args.retry_pattern,
                "routes": ["europepmc_xml", "pmc_efetch", "openalex_pdf", "openalex_html"],
                "user_agent": lib.USER_AGENT, "ncbi_rate_per_s": 2.5, "openalex_rate_per_s": 4.5}
    n_cached = sum(1 for a in attempts.values() if a.get("ok"))
    print(f"[{dt.datetime.now():%H:%M:%S}] pool {len(pool)} screened-in records | already cached {n_cached} | "
          f"previously failed {sum(1 for a in attempts.values() if not a.get('ok'))} | to fetch now {len(todo)}",
          flush=True)

    t0 = time.time()
    lock = threading.Lock()
    counts: Counter = Counter()
    fh = open(ATTEMPTS, "a")
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(acquire, r): r for r in todo}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    res = f.result()
                except Exception as e:  # noqa: BLE001 - one bad record must not stop the run
                    r = futs[f]
                    res = {"record_id": r["record_id"], "doi": r.get("doi"), "route": "none", "ok": False,
                           "n_chars": 0, "routes_tried": f"error:{type(e).__name__}:{str(e)[:120]}"}
                res["ts"] = dt.datetime.now().isoformat(timespec="seconds")
                with lock:
                    attempts[res["record_id"]] = res
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()
                    counts[res["route"]] += 1
                if i % 50 == 0 or i == len(todo):
                    el = time.time() - t0
                    ok = sum(v for k, v in counts.items() if k != "none")
                    print(f"  [{dt.datetime.now():%H:%M:%S}] {i}/{len(todo)} | retrieved {ok} ({ok / i:.0%}) | "
                          f"{dict(counts)} | {el / 60:.0f} min | ETA "
                          f"{(len(todo) - i) / max(i / el, 1e-9) / 60:.0f} min | "
                          f"epmc breaker openings {EPMC_BREAKER.n_opened}", flush=True)
                if i % args.checkpoint_every == 0:
                    write_outputs(pool, attempts, t0, settings, previous_routes, done=False)
    finally:
        fh.close()
    summary = write_outputs(pool, attempts, t0, settings, previous_routes, done=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
