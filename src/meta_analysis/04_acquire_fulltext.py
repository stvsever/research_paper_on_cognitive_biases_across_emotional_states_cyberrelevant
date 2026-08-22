"""Stage 18.4 - Multi-source open-access full-text acquisition.

Title/abstract screening leaves several thousand candidate reports, but an
abstract almost never carries the statistic, the sample size and the direction
of the focal contrast at once. Effect extraction therefore needs the report
body, and the size of the final evidence base is set almost entirely by how many
bodies can actually be retrieved.

Four open-access routes are tried in order of text quality, and the first that
returns usable text wins:

  1. Europe PMC full-text XML  (PMC open-access subset; cleanest structure)
  2. PubMed Central via PMID   (records indexed in MEDLINE but not in the
                                Europe PMC OA result set)
  3. Unpaywall best OA location, PDF  (publisher and repository PDFs)
  4. Unpaywall best OA location, HTML (landing pages that serve the full text)

Every retrieved body is cached on disk under its record id, so re-runs and
partial runs are cheap, and a provenance row is written for every attempt so the
retrieval rate is auditable per route.

Usage:  python3 src/meta_analysis/04_acquire_fulltext.py [--limit 4500] [--workers 16]
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
UNPAYWALL = "https://api.unpaywall.org/v2/{doi}"

CACHE = lib.OUT / "_fulltext_cache"
CACHE.mkdir(parents=True, exist_ok=True)

MIN_CHARS = 4000  # below this the "full text" is a stub, an error page or an abstract

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": f"cbias-meta-analysis/2.0 (mailto:{lib.MAILTO})",
})
_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=128, max_retries=0)
SESSION.mount("https://", _ADAPTER)
SESSION.mount("http://", _ADAPTER)

_UP_LOCK = threading.Lock()
_UP_LAST = [0.0]
UNPAYWALL_MIN_INTERVAL = 0.06


# ── Text normalisation ────────────────────────────────────────────────────────

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _clean_xml(xml: str) -> str:
    """Strip markup but keep sentence boundaries, and drop the reference list."""
    xml = re.sub(r"<ref-list.*?</ref-list>", " ", xml, flags=re.S | re.I)
    xml = re.sub(r"<back.*?</back>", " ", xml, flags=re.S | re.I)
    xml = re.sub(r"</(p|sec|title|td|tr|abstract)>", ". ", xml, flags=re.I)
    txt = _TAG.sub(" ", xml)
    txt = (txt.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
              .replace("&#x000a0;", " ").replace("&#x2009;", " ").replace("&#x2013;", "-"))
    return _WS.sub(" ", txt).strip()


def _clean_html(html: str) -> str:
    html = re.sub(r"<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    return _clean_xml(html)


def _pdf_to_text(blob: bytes) -> str:
    """Extract text from a PDF, preferring pdfplumber and falling back to pypdf."""
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(blob)) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages[:60]]
        txt = _WS.sub(" ", " ".join(pages)).strip()
        if len(txt) >= MIN_CHARS:
            return txt
    except Exception:  # noqa: BLE001 - malformed PDFs are expected at this volume
        pass
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(blob))
        txt = " ".join((p.extract_text() or "") for p in reader.pages[:60])
        return _WS.sub(" ", txt).strip()
    except Exception:  # noqa: BLE001
        return ""


# ── Retrieval routes ──────────────────────────────────────────────────────────

def _epmc_ids(row: pd.Series) -> tuple[str, str]:
    """Resolve (pmcid, pmid) for a record, querying Europe PMC when absent."""
    pmcid = str(row.get("pmcid") or "")
    pmid = str(row.get("pmid") or "")
    if pmcid.startswith("PMC"):
        return pmcid, pmid
    doi = str(row.get("doi") or "")
    if not doi:
        return "", pmid
    try:
        r = SESSION.get(EPMC_SEARCH, params={
            "query": f'DOI:"{doi}"', "format": "json", "pageSize": 1, "resultType": "lite"},
            timeout=40)
        res = r.json().get("resultList", {}).get("result", [])
        if res:
            return str(res[0].get("pmcid") or ""), str(res[0].get("pmid") or pmid)
    except Exception:  # noqa: BLE001
        pass
    return "", pmid


def _route_epmc(pmcid: str) -> str:
    if not pmcid.startswith("PMC"):
        return ""
    legacy = CACHE / f"{pmcid}.txt"
    if legacy.exists():
        txt = legacy.read_text()
        if len(txt) >= MIN_CHARS:
            return txt
    try:
        r = SESSION.get(EPMC_FULLTEXT.format(pmcid=pmcid), timeout=70)
        if r.status_code != 200 or "<" not in r.text[:400]:
            return ""
        return _clean_xml(r.text)
    except Exception:  # noqa: BLE001
        return ""


def _route_pmc_efetch(pmcid: str) -> str:
    if not pmcid.startswith("PMC"):
        return ""
    try:
        r = SESSION.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pmc", "id": pmcid.replace("PMC", ""), "rettype": "xml",
                    "tool": "cbias-meta", "email": lib.MAILTO},
            timeout=70)
        if r.status_code != 200 or "<" not in r.text[:400]:
            return ""
        return _clean_xml(r.text)
    except Exception:  # noqa: BLE001
        return ""


def _unpaywall_locations(doi: str) -> list[dict]:
    if not doi:
        return []
    with _UP_LOCK:
        gap = UNPAYWALL_MIN_INTERVAL - (time.time() - _UP_LAST[0])
        if gap > 0:
            time.sleep(gap)
        _UP_LAST[0] = time.time()
    try:
        r = SESSION.get(UNPAYWALL.format(doi=doi), params={"email": lib.MAILTO}, timeout=40)
        if r.status_code != 200:
            return []
        js = r.json()
        locs = [js.get("best_oa_location")] + (js.get("oa_locations") or [])
        return [x for x in locs if isinstance(x, dict)]
    except Exception:  # noqa: BLE001
        return []


def _fetch_url_text(url: str, expect_pdf: bool) -> str:
    try:
        r = SESSION.get(url, timeout=70, allow_redirects=True,
                        headers={"Accept": "application/pdf,text/html;q=0.9"})
        if r.status_code != 200:
            return ""
        ctype = (r.headers.get("Content-Type") or "").lower()
        body = r.content
        if "pdf" in ctype or body[:5] == b"%PDF-" or (expect_pdf and len(body) > 20000):
            return _pdf_to_text(body)
        if "html" in ctype or "xml" in ctype:
            return _clean_html(r.text)
    except Exception:  # noqa: BLE001
        return ""
    return ""


def acquire(row: pd.Series) -> dict:
    """Try every route in quality order; return provenance for the first success."""
    rid = row["record_id"]
    cached = CACHE / f"{rid}.txt"
    if cached.exists():
        txt = cached.read_text()
        if len(txt) >= MIN_CHARS:
            return {"record_id": rid, "route": "cache", "n_chars": len(txt), "ok": True}

    pmcid, _pmid = _epmc_ids(row)
    doi = str(row.get("doi") or "")

    attempts: list[tuple[str, callable]] = [
        ("europepmc_xml", lambda: _route_epmc(pmcid)),
        ("pmc_efetch", lambda: _route_pmc_efetch(pmcid)),
    ]
    txt, route = "", ""
    for name, fn in attempts:
        txt = fn()
        if len(txt) >= MIN_CHARS:
            route = name
            break

    if len(txt) < MIN_CHARS and doi:
        for loc in _unpaywall_locations(doi)[:3]:
            for key, is_pdf in (("url_for_pdf", True), ("url_for_landing_page", False), ("url", False)):
                u = loc.get(key)
                if not u:
                    continue
                cand = _fetch_url_text(u, expect_pdf=is_pdf)
                if len(cand) >= MIN_CHARS:
                    txt, route = cand, f"unpaywall_{'pdf' if is_pdf else 'html'}"
                    break
            if route:
                break

    if len(txt) >= MIN_CHARS:
        cached.write_text(txt[:900_000])
        return {"record_id": rid, "route": route, "n_chars": len(txt), "ok": True,
                "pmcid": pmcid, "doi": doi}
    return {"record_id": rid, "route": "none", "n_chars": len(txt), "ok": False,
            "pmcid": pmcid, "doi": doi}


# ── Candidate ranking ─────────────────────────────────────────────────────────

def select_pool(df: pd.DataFrame, limit: int, per_family: int, per_block: int) -> pd.DataFrame:
    """Rank screened-in records for retrieval and guarantee construct coverage.

    Ranking favours reports that match the core emotion-to-judgment paradigm and
    that already show an inferential statistic in the abstract, because those are
    the reports whose bodies most often yield a codable contrast. Stratification
    by bias family and emotion block then protects breadth against the tendency
    of overall rank to concentrate on the largest literatures.
    """
    pool = df[df["screen_decision"] == "include"].copy()
    pool["has_quant"] = (pool["n_quant"] > 0).astype(int)
    pool["core"] = pool["n_core_paradigm"].clip(upper=4)
    pool["priority"] = (3.0 * pool["core"] + 2.0 * pool["has_quant"]
                        + 1.5 * (pool["n_predictor"] > 0).astype(int)
                        + 0.08 * pool["score"])
    pool = pool.sort_values("priority", ascending=False)

    keep: list[str] = []
    for _fam, grp in pool.groupby("top_bias_family"):
        keep += grp["record_id"].head(per_family).tolist()
    exploded = pool.explode("emotion_blocks")
    for _blk, grp in exploded.groupby("emotion_blocks"):
        keep += grp["record_id"].head(per_block).tolist()
    keep = list(dict.fromkeys(keep))
    rest = [r for r in pool["record_id"] if r not in set(keep)]
    keep += rest[: max(0, limit - len(keep))]
    sel = pool[pool["record_id"].isin(set(keep[:limit]))].copy()
    return sel.sort_values("priority", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=4500)
    ap.add_argument("--per-family", type=int, default=320)
    ap.add_argument("--per-block", type=int, default=90)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    df = pd.read_parquet(lib.OUT / "03_records_screened.parquet")
    sel = select_pool(df, args.limit, args.per_family, args.per_block)
    sel[["record_id", "doi", "pmcid", "pmid", "title", "year", "priority"]].to_parquet(
        lib.OUT / "04_fulltext_pool.parquet", index=False)
    print(f"Full-text pool: {len(sel)} of {int((df['screen_decision'] == 'include').sum())} "
          f"screened-in records ({int((sel['core'] > 0).sum())} core-paradigm, "
          f"{int(sel['has_quant'].sum())} with an abstract statistic)", flush=True)

    t0 = time.time()
    prov: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(acquire, r) for _, r in sel.iterrows()]
        for i, f in enumerate(as_completed(futs), 1):
            prov.append(f.result())
            if i % 100 == 0 or i == len(sel):
                ok = sum(p["ok"] for p in prov)
                el = time.time() - t0
                print(f"  {i}/{len(sel)} | {ok} retrieved ({ok / i:.0%}) | "
                      f"{el:.0f}s | ETA {(len(sel) - i) / max(i / el, 1e-9):.0f}s", flush=True)

    pv = pd.DataFrame(prov)
    pv.to_csv(lib.OUT / "04_fulltext_provenance.csv", index=False)
    summary = {
        "n_attempted": int(len(pv)),
        "n_retrieved": int(pv["ok"].sum()),
        "retrieval_rate": float(pv["ok"].mean()),
        "by_route": pv.loc[pv["ok"], "route"].value_counts().to_dict(),
        "median_chars": float(pv.loc[pv["ok"], "n_chars"].median()) if pv["ok"].any() else 0.0,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    lib.save_json(summary, "04_fulltext_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
