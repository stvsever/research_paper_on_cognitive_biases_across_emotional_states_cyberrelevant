"""Stage 18.1 - Systematic multi-source record harvest.

Builds a structured Boolean query grid over (emotion construct group x cognitive
bias family) and executes it against Europe PMC and Crossref (and, in the
original August 2026 run, OpenAlex), plus cyber-context and paradigm queries.
A second, leaf-level recall layer queries every leaf of the current taxonomy and
the external catalogue terms. Every raw record is stored with its provenance,
every query is logged with its hit count, and each harvest phase is written to
its own raw file with its run date, so the identification step of the PRISMA
flow is fully auditable.

Phases (one raw file per phase: 01_records_raw_<phase>.parquet)
----------------------------------------------------------------
epmc_crossref  2026-08-22  305-query grid on Europe PMC (700 records per query)
                           and Crossref (100 rows per query). Kept as harvested.
openalex       2026-08-22  the same grid on OpenAlex (citation- and relevance-ranked).
                           Kept as harvested. OpenAlex search and filter pages draw
                           on a shared daily credit budget, so this phase only runs
                           with --allow-openalex-search.
grid_update    re-run of the 305-query grid with an upper date bound (the run
               date) and no lower bound. Europe PMC: the full-range query (up to
               --epmc-cap records, relevance order) and, for every query whose hit
               count exceeds the cap, an update-window query (published since
               --update-from or indexed since --indexed-from) so that every record
               added since the previous harvest is retrieved. Crossref: the full
               range and the update window, records with an abstract only.
leaf_recall    blocks of 6 to 10 bias terms covering every leaf of
               src/ontologies/taxonomy/taxonomy_cognitive_biases_cyberrelevant.json
               (leaf phrase, standard aliases and plural variants) and the external
               catalogue terms, each block AND an emotion block AND a design block,
               on Europe PMC title and abstract. Crossref has no Boolean operators:
               one relevance query per bias term with the anchor word "emotion".

Privacy: requests carry the generic client name in _lib.USER_AGENT and no
contact address, mailto or email parameter.

Usage
-----
python3 src/meta_analysis/01_harvest_records.py --phase grid_update,leaf_recall
python3 src/meta_analysis/01_harvest_records.py --phase grid_update,leaf_recall --assemble-only
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import importlib.util
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ma_lib", _HERE / "_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)
_spec_lt = importlib.util.spec_from_file_location("ma_leaf_terms", _HERE / "_leaf_terms.py")
leaf_terms = importlib.util.module_from_spec(_spec_lt)
_spec_lt.loader.exec_module(leaf_terms)

OPENALEX = "https://api.openalex.org/works"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_POST = "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST"
CROSSREF = "https://api.crossref.org/works"

HARVEST_CACHE = lib.OUT / "_harvest_cache"

# Emotion query groups: coarser than the 35 operationalisation blocks so that the
# query grid stays tractable while still spanning the affective space.
EMOTION_GROUPS: dict[str, list[str]] = {
    "anger_frustration": ["anger", "angry", "frustration", "provocation"],
    "fear_anxiety_threat": ["fear", "anxiety", "anxious", "threat", "worry"],
    "sadness_grief": ["sadness", "sad mood", "dysphoria", "grief", "depressed mood"],
    "happiness_positive": ["happiness", "positive mood", "positive affect", "happy mood"],
    "excitement_enthusiasm": ["excitement", "enthusiasm", "exhilaration", "elation"],
    "calm_relaxation_relief": ["relaxation", "calmness", "serenity", "relief"],
    "disgust": ["disgust", "revulsion", "moral disgust"],
    "guilt_shame_embarrassment": ["guilt", "shame", "embarrassment", "humiliation"],
    "pride_gratitude_hope": ["pride", "gratitude", "hope", "optimism"],
    "surprise_awe_curiosity": ["surprise", "awe", "curiosity", "astonishment"],
    "amusement_nostalgia": ["amusement", "humor", "nostalgia"],
    "love_affection_compassion": ["affection", "compassion", "empathy", "romantic love"],
    "envy_jealousy_contempt": ["envy", "jealousy", "contempt", "schadenfreude"],
    "trust_distrust_suspicion": ["interpersonal trust", "distrust", "suspicion", "mistrust"],
    "stress_tension_pressure": ["acute stress", "psychosocial stress", "time pressure", "tension"],
    "loneliness_exclusion": ["loneliness", "social exclusion", "ostracism", "rejection"],
    "helplessness_control": ["helplessness", "powerlessness", "perceived control", "loss of control"],
    "boredom_fatigue_depletion": ["boredom", "mental fatigue", "ego depletion", "sleep deprivation"],
    "confusion_uncertainty": ["uncertainty", "ambiguity", "confusion"],
    "vulnerability_insecurity": ["vulnerability", "insecurity", "perceived vulnerability"],
    "generic_mood_induction": ["mood induction", "emotion induction", "incidental emotion", "affective state"],
    "regret_disappointment": ["regret", "disappointment", "counterfactual thinking", "anticipated regret"],
    "craving_desire_anticipation": ["craving", "desire", "anticipation", "appetitive motivation"],
    "moral_outrage_indignation": ["moral outrage", "moral emotion", "indignation", "righteous anger"],
    "arousal_activation": ["emotional arousal", "physiological arousal", "affective arousal", "autonomic arousal"],
}

# Compact, high-precision bias phrase sets used for retrieval (screening later
# uses the full 333-term lexicon).
BIAS_QUERY_TERMS: dict[str, list[str]] = {
    "attention_salience_and_signal_detection_biases": [
        "attentional bias", "attentional narrowing", "inattentional blindness",
        "alarm fatigue", "salience bias", "vigilance decrement", "negativity bias"],
    "trust_source_credibility_and_truth_judgment_biases": [
        "illusory truth effect", "truth bias", "source credibility", "halo effect",
        "mere exposure effect", "processing fluency", "deception detection"],
    "evidence_search_hypothesis_testing_and_belief_updating_biases": [
        "confirmation bias", "anchoring effect", "framing effect", "base rate neglect",
        "belief perseverance", "motivated reasoning", "selective exposure", "conjunction fallacy"],
    "memory_familiarity_and_source_monitoring_biases": [
        "availability heuristic", "hindsight bias", "source monitoring", "false memory",
        "misinformation effect", "memory distortion"],
    "risk_probability_uncertainty_and_outcome_valuation_biases": [
        "loss aversion", "risk taking", "risk perception", "optimism bias",
        "probability neglect", "ambiguity aversion", "endowment effect", "status quo bias"],
    "temporal_choice_default_action_and_commitment_biases": [
        "delay discounting", "temporal discounting", "sunk cost", "escalation of commitment",
        "present bias", "illusion of control", "intertemporal choice"],
    "social_influence_authority_affiliation_and_identity_biases": [
        "conformity", "social proof", "obedience to authority", "persuasion",
        "psychological reactance", "ingroup favoritism", "compliance"],
    "self_assessment_attribution_and_metacognitive_biases": [
        "overconfidence", "self-serving bias", "fundamental attribution error",
        "planning fallacy", "metacognitive accuracy", "confidence calibration"],
    "interface_choice_architecture_automation_and_warning_response_biases": [
        "automation bias", "trust in automation", "algorithm aversion", "choice overload",
        "decoy effect", "default effect", "warning compliance"],
    "privacy_disclosure_and_self_presentation_biases": [
        "privacy paradox", "self-disclosure", "online disinhibition", "illusion of transparency",
        "third-person effect", "privacy concern"],
    "affective_evaluation_and_mood_congruent_judgment_biases": [
        "affect heuristic", "mood-congruent judgment", "affect infusion",
        "affect-as-information", "hot-cold empathy gap", "misattribution of arousal"],
}

# Family-agnostic paradigm queries. The family x emotion grid retrieves work that
# names a bias construct explicitly; these retrieve the classical emotion-to-judgment
# paradigm literature, which often names the manipulation and the outcome instead.
PARADIGM_QUERIES: list[tuple[str, str]] = [
    ("paradigm", '("mood induction") AND (judgment OR judgement OR decision OR estimate OR risk)'),
    ("paradigm", '("incidental emotion" OR "incidental affect") AND (judgment OR decision OR choice)'),
    ("paradigm", '("integral affect" OR "anticipatory affect") AND (risk OR choice OR decision)'),
    ("paradigm", '(anger OR fear OR sadness) AND ("risk perception" OR "risk estimates" OR "risk judgments")'),
    ("paradigm", '("appraisal tendency" OR "appraisal-tendency framework") AND (judgment OR decision)'),
    ("paradigm", '("affect-as-information" OR "feelings-as-information") AND (judgment OR evaluation)'),
    ("paradigm", '("emotion regulation" OR reappraisal OR suppression) AND (decision making OR risk taking)'),
    ("paradigm", '("acute stress" OR cortisol) AND ("decision making" OR "risk taking" OR "cognitive control")'),
    ("paradigm", '("state anxiety") AND ("decision making" OR "information processing" OR "attention")'),
    ("paradigm", '("positive affect" OR "negative affect") AND ("heuristic processing" OR "systematic processing")'),
    ("paradigm", '("emotional state") AND ("cognitive bias" OR "judgment bias" OR "decision bias")'),
    ("paradigm", '("affective forecasting" OR "hot-cold empathy gap") AND (decision OR choice OR prediction)'),
    ("paradigm", '(happy OR sad) AND ("persuasion" OR "message processing" OR "argument quality")'),
    ("paradigm", '("emotional arousal") AND (memory OR "eyewitness" OR "false memory" OR recognition)'),
    ("paradigm", '("time pressure" OR "cognitive load") AND (heuristic OR bias OR "decision quality")'),
    ("paradigm", '("mood congruent" OR "mood congruency") AND (judgment OR memory OR evaluation)'),
    ("paradigm", '(disgust OR contempt) AND ("moral judgment" OR evaluation OR "willingness to pay")'),
    ("paradigm", '(gratitude OR pride OR hope) AND ("decision making" OR "risk" OR "trust")'),
    ("paradigm", '("social exclusion" OR ostracism) AND (conformity OR trust OR "risk taking" OR compliance)'),
    ("paradigm", '(boredom OR "mental fatigue" OR "sleep deprivation") AND (vigilance OR "decision making" OR error)'),
]

CYBER_QUERIES: list[tuple[str, str]] = [
    ("cyber", '("phishing") AND (emotion OR affect OR mood OR anger OR fear OR stress)'),
    ("cyber", '("social engineering") AND (emotion OR affect OR persuasion OR compliance)'),
    ("cyber", '("security warning" OR "security warnings") AND (habituation OR compliance OR attention)'),
    ("cyber", '("cybersecurity behavior" OR "security behaviour") AND (emotion OR affect OR stress)'),
    ("cyber", '("online scam" OR "internet fraud" OR "fraud susceptibility") AND (emotion OR affect OR age)'),
    ("cyber", '("misinformation" OR "fake news") AND (emotion OR anger OR anxiety OR affect)'),
    ("cyber", '("password" OR "authentication") AND (fatigue OR compliance OR risk perception)'),
    ("cyber", '("insider threat" OR "security compliance") AND (stress OR affect OR emotion)'),
    ("cyber", '("privacy decision" OR "privacy disclosure") AND (emotion OR affect OR mood)'),
    ("cyber", '("warning fatigue" OR "alert fatigue") AND (operator OR analyst OR user)'),
]

# Leaf-level recall layer: the emotion block is every term of the emotion groups above
# plus the generic affect vocabulary; the design block keeps the layer on primary
# experimental and manipulated-state research.
GENERIC_EMOTION_TERMS = ["emotion*", "mood", "affect*", "feeling*", "stress", "arousal"]
DESIGN_BLOCK = "experiment* OR induc* OR manipulat* OR random*"
CROSSREF_LEAF_ANCHOR = "emotion"


def _q(t: str) -> str:
    return '"' + t.replace('"', "") + '"'


def grid_queries() -> list[dict]:
    """The 305-query grid in its original order; qids are stable across runs."""
    out: list[dict] = []
    for fam, bterms in BIAS_QUERY_TERMS.items():
        bpart = " OR ".join(_q(t) for t in bterms)
        for emo, eterms in EMOTION_GROUPS.items():
            epart = " OR ".join(_q(t) for t in eterms)
            out.append({"label": fam, "emotion_group": emo, "query": f"({epart}) AND ({bpart})"})
    for fam, q in CYBER_QUERIES:
        out.append({"label": fam, "emotion_group": "cyber_context", "query": q})
    for fam, q in PARADIGM_QUERIES:
        out.append({"label": fam, "emotion_group": "paradigm", "query": q})
    for i, item in enumerate(out, 1):
        item["qid"] = f"grid{i:03d}"
    return out


def emotion_block() -> str:
    terms: list[str] = []
    for eterms in EMOTION_GROUPS.values():
        for t in eterms:
            if t not in terms:
                terms.append(t)
    return " OR ".join([_q(t) for t in terms] + GENERIC_EMOTION_TERMS)


def leaf_queries_epmc() -> list[dict]:
    eb = emotion_block()
    out = []
    for i, b in enumerate(leaf_terms.leaf_blocks(), 1):
        bpart = " OR ".join(_q(t) for t in b["terms"])
        out.append({
            "qid": f"leaf{i:03d}",
            "label": f"leaf_recall:{b['family']}",
            "emotion_group": "all_emotion_terms",
            "block_id": b["block_id"],
            "block_leaves": "|".join(b["labels"]),
            "query": f"TITLE_ABS:({bpart}) AND TITLE_ABS:({eb}) AND TITLE_ABS:({DESIGN_BLOCK})",
        })
    return out


def leaf_queries_crossref() -> list[dict]:
    """One relevance query per bias term (no plural variants: Crossref matching is
    not phrase-exact), in block order so the qids are stable."""
    out, seen = [], set()
    plurals = set(leaf_terms._PLURAL.values())
    for b in leaf_terms.leaf_blocks():
        for t in b["terms"]:
            words = t.split()
            if len(words) >= 2 and words[-1] in plurals:
                continue
            if t in seen:
                continue
            seen.add(t)
            out.append({
                "qid": f"leafcr{len(out) + 1:03d}",
                "label": f"leaf_recall:{b['family']}",
                "emotion_group": "anchor_emotion",
                "block_id": b["block_id"],
                "block_leaves": "|".join(b["labels"]),
                "query": f"{t} {CROSSREF_LEAF_ANCHOR}",
            })
    return out


# ── HTTP ──────────────────────────────────────────────────────────────────────

def _session(pool: int = 16) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": lib.USER_AGENT, "Accept": "application/json"})
    ad = requests.adapters.HTTPAdapter(pool_connections=pool, pool_maxsize=pool * 2, max_retries=0)
    s.mount("https://", ad)
    return s


EPMC_SESSION = _session(16)
CR_SESSION = _session(2)
OA_SESSION = _session(2)
_CR_LOCK = threading.Lock()
_CR_LAST = [0.0]
CR_MIN_INTERVAL = 1.1  # Crossref public pool: one request at a time, at most one per second


def epmc_page(query: str, page_size: int, cursor: str, result_type: str = "core") -> dict | None:
    """One Europe PMC page, POSTed (the leaf-layer queries are long), with back-off on
    the 5xx responses the service returns under load."""
    data = {"query": query, "format": "json", "pageSize": page_size,
            "resultType": result_type, "cursorMark": cursor}
    delay = 5.0
    for attempt in range(9):
        size = data["pageSize"]
        try:
            r = EPMC_SESSION.post(EPMC_POST, data=data, timeout=150)
            if r.status_code == 200:
                js = r.json()
                if "resultList" in js:
                    return js
            elif r.status_code not in (429, 500, 502, 503, 504):
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(delay)
        delay = min(delay * 1.8, 90.0)
        if attempt >= 3 and size > 100:  # large pages time out first under load
            data["pageSize"] = max(100, size // 2)
    return None


def epmc_query(query: str, target: int) -> tuple[int | None, list[dict], str]:
    """Cursor-paged retrieval of up to `target` records. Returns (hitCount, records, status)."""
    out: list[dict] = []
    cursor, hit = "*", None
    while True:
        want = 500 if target is None else max(1, min(500, target - len(out)))
        js = epmc_page(query, want, cursor)
        if js is None:
            return hit, out, ("partial" if out else "failed")
        if hit is None:
            hit = int(js.get("hitCount") or 0)
            if target is None or target > hit:
                target = hit
        page = js.get("resultList", {}).get("result", [])
        out += page
        nxt = js.get("nextCursorMark", "")
        if not page or not nxt or nxt == cursor or len(out) >= target:
            break
        cursor = nxt
    return hit, out[:target], "ok"


def epmc_hitcount(query: str) -> int | None:
    js = epmc_page(query, 1, "*", result_type="idlist")
    return None if js is None else int(js.get("hitCount") or 0)


def crossref_query(text: str, rows: int, filt: str) -> tuple[int | None, list[dict], str]:
    params = {
        "query.bibliographic": text,
        "rows": min(rows, 1000),
        "filter": filt,
        "select": "DOI,title,abstract,issued,container-title,is-referenced-by-count,type,author",
    }
    delay = 4.0
    for _attempt in range(7):
        with _CR_LOCK:
            gap = CR_MIN_INTERVAL - (time.time() - _CR_LAST[0])
            if gap > 0:
                time.sleep(gap)
            try:
                r = CR_SESSION.get(CROSSREF, params=params, timeout=90)
            except requests.RequestException:
                r = None
            _CR_LAST[0] = time.time()
        if r is not None and r.status_code == 200:
            try:
                msg = r.json().get("message", {})
                return int(msg.get("total-results") or 0), msg.get("items", []), "ok"
            except ValueError:
                pass
        elif r is not None and r.status_code not in (429, 500, 502, 503, 504):
            return None, [], f"failed_http_{r.status_code}"
        time.sleep(delay)
        delay = min(delay * 2, 120.0)
    return None, [], "failed"


def _crossref_bag(query: str) -> str:
    """Crossref has no Boolean operators: the grid query becomes its bag of words."""
    return re.sub(r"\s+", " ", query.replace('"', " ").replace("(", " ").replace(")", " ")
                  .replace(" AND ", " ").replace(" OR ", " ")).strip()


def openalex_query(query: str, per_page: int, sort: str = "cited_by_count:desc") -> list[dict]:
    """OpenAlex title-and-abstract search (original August phase only). Search and filter
    pages are charged against a shared daily credit budget; see --allow-openalex-search."""
    params = {
        "filter": f"title_and_abstract.search:{query},type:article,has_abstract:true",
        "per-page": min(per_page, 200),
        "sort": sort,
        "select": "id,doi,title,publication_year,abstract_inverted_index,cited_by_count,"
                  "primary_location,open_access,type,language,authorships",
    }
    for attempt in range(4):
        time.sleep(1.2)
        try:
            r = OA_SESSION.get(OPENALEX, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(4.0 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json().get("results", [])
        except Exception:  # noqa: BLE001
            time.sleep(1.0 * (attempt + 1))
    return []


# ── Record normalisation ──────────────────────────────────────────────────────

def _oa_row(w: dict, fam: str, emo: str, query: str) -> dict:
    loc = w.get("primary_location") or {}
    src = (loc.get("source") or {}) if isinstance(loc, dict) else {}
    auths = w.get("authorships") or []
    first = ""
    if auths:
        first = ((auths[0].get("author") or {}).get("display_name") or "").split()[-1]
    return {
        "source_db": "openalex",
        "ext_id": (w.get("id") or "").rsplit("/", 1)[-1],
        "doi": (w.get("doi") or "").replace("https://doi.org/", "").lower(),
        "title": w.get("title") or "",
        "abstract": lib.invert_abstract(w.get("abstract_inverted_index")),
        "year": w.get("publication_year"),
        "venue": src.get("display_name") or "",
        "citations": w.get("cited_by_count") or 0,
        "language": w.get("language") or "",
        "oa_status": (w.get("open_access") or {}).get("oa_status") or "",
        "first_author": first,
        "q_family": fam,
        "q_emotion_group": emo,
        "query": query,
    }


def _epmc_row(w: dict, fam: str, emo: str, query: str) -> dict:
    jinfo = w.get("journalInfo") or {}
    venue = ((jinfo.get("journal") or {}).get("title") or w.get("journalTitle")
             or (w.get("bookOrReportDetails") or {}).get("publisher") or "")
    return {
        "source_db": "europepmc",
        "ext_id": w.get("id") or "",
        "doi": (w.get("doi") or "").lower(),
        "title": w.get("title") or "",
        "abstract": w.get("abstractText") or "",
        "year": int(w.get("pubYear") or 0) or None,
        "venue": venue,
        "citations": int(w.get("citedByCount") or 0),
        "language": w.get("language") or "",
        "oa_status": "oa" if w.get("isOpenAccess") == "Y" else "",
        "first_author": (w.get("authorString") or "").split(",")[0].split()[0] if w.get("authorString") else "",
        "pmcid": w.get("pmcid") or "",
        "pmid": w.get("pmid") or "",
        "pub_date": w.get("firstPublicationDate") or "",
        "q_family": fam,
        "q_emotion_group": emo,
        "query": query,
    }


def _crossref_row(w: dict, fam: str, emo: str, query: str) -> dict:
    title = (w.get("title") or [""])[0]
    abst = re.sub(r"<[^>]+>", " ", w.get("abstract") or "")
    abst = re.sub(r"\s+", " ", abst).strip()
    abst = re.sub(r"^(abstract|summary)\s*[:.]?\s+", "", abst, flags=re.I)
    issued = ((w.get("issued") or {}).get("date-parts") or [[None]])[0]
    auth = w.get("author") or []
    return {
        "source_db": "crossref",
        "ext_id": w.get("DOI", ""),
        "doi": (w.get("DOI") or "").lower(),
        "title": re.sub(r"<[^>]+>", " ", title).strip(),
        "abstract": abst,
        "year": issued[0] if issued and issued[0] else None,
        "venue": (w.get("container-title") or [""])[0],
        "citations": int(w.get("is-referenced-by-count") or 0),
        "language": w.get("language") or "",
        "oa_status": "",
        "first_author": (auth[0].get("family") or "") if auth else "",
        "pub_date": "-".join(str(x) for x in issued if x) if issued and issued[0] else "",
        "q_family": fam,
        "q_emotion_group": emo,
        "query": query,
    }


# ── Per-query cache (resumable runs) ──────────────────────────────────────────

def _cache_path(phase: str, source: str, qid: str) -> Path:
    return HARVEST_CACHE / phase / source / f"{qid}.json.gz"


def _cache_load(phase: str, source: str, qid: str) -> dict | None:
    p = _cache_path(phase, source, qid)
    if not p.exists():
        return None
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            obj = json.load(fh)
        return obj if obj.get("meta", {}).get("status") in ("ok", "partial") else None
    except (OSError, ValueError):
        return None


def _cache_save(phase: str, source: str, qid: str, meta: dict, rows: list[dict]) -> None:
    p = _cache_path(phase, source, qid)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump({"meta": meta, "rows": rows}, fh)
    tmp.replace(p)


# ── Phase tasks ───────────────────────────────────────────────────────────────

def _epmc_task(phase: str, item: dict, full: str, cap: int, update: str | None,
               update_cap: int, run_date: str) -> dict:
    """One Europe PMC query: full range up to `cap`; when hits exceed the cap, also the
    update window (records added since the previous harvest), up to `update_cap`."""
    qid = item["qid"]
    cached = _cache_load(phase, "europepmc", qid)
    if cached:
        return cached["meta"]
    t0 = time.time()
    hit, recs, status = epmc_query(full, cap)
    rows = [{**_epmc_row(w, item["label"], item["emotion_group"], item["query"]),
             "qid": qid, "window": "full"} for w in recs]
    meta = {"phase": phase, "source": "europepmc", "qid": qid, "label": item["label"],
            "emotion_group": item["emotion_group"], "block_id": item.get("block_id", ""),
            "block_leaves": item.get("block_leaves", ""), "query": item["query"],
            "query_sent": full, "hit_count": hit, "hit_count_kind": "boolean",
            "cap": cap, "n_retrieved": len(rows), "status": status, "run_date": run_date}
    if update and hit is not None and hit > cap and status == "ok":
        uhit, urecs, ustatus = epmc_query(update, update_cap)
        rows += [{**_epmc_row(w, item["label"], item["emotion_group"], item["query"]),
                  "qid": qid, "window": "update"} for w in urecs]
        meta.update({"update_query_sent": update, "update_hit_count": uhit, "update_cap": update_cap,
                     "update_n_retrieved": len(urecs), "update_status": ustatus})
        if ustatus != "ok":
            meta["status"] = "partial"
    meta["elapsed_s"] = round(time.time() - t0, 1)
    if meta["status"] in ("ok", "partial"):
        _cache_save(phase, "europepmc", qid, meta, rows)
    return meta


def _crossref_task(phase: str, item: dict, text: str, rows_cap: int, filt: str, window: str,
                   run_date: str, qid_suffix: str = "") -> dict:
    qid = item["qid"] + qid_suffix
    cached = _cache_load(phase, "crossref", qid)
    if cached:
        return cached["meta"]
    t0 = time.time()
    total, items, status = crossref_query(text, rows_cap, filt)
    rows = [{**_crossref_row(w, item["label"], item["emotion_group"], item["query"]),
             "qid": qid, "window": window} for w in items]
    meta = {"phase": phase, "source": "crossref", "qid": qid, "label": item["label"],
            "emotion_group": item["emotion_group"], "block_id": item.get("block_id", ""),
            "block_leaves": item.get("block_leaves", ""), "query": item["query"],
            "query_sent": text, "filter": filt, "hit_count": total,
            "hit_count_kind": "relevance_total_bag_of_words", "cap": rows_cap,
            "n_retrieved": len(rows), "status": status, "run_date": run_date,
            "elapsed_s": round(time.time() - t0, 1)}
    if status == "ok":
        _cache_save(phase, "crossref", qid, meta, rows)
    return meta


def build_tasks(phase: str, args) -> tuple[list[tuple], list[tuple]]:
    """(europepmc tasks, crossref tasks) as (callable, args) tuples."""
    rd = args.run_date
    full_bound = f"FIRST_PDATE:[* TO {rd}]"
    update_bound = (f"(FIRST_PDATE:[{args.update_from} TO {rd}] OR "
                    f"CREATION_DATE:[{args.indexed_from} TO {rd}])")
    ep, cr = [], []
    if phase == "grid_update":
        for item in grid_queries():
            full = f"({item['query']}) AND HAS_ABSTRACT:Y AND {full_bound}"
            upd = f"({item['query']}) AND HAS_ABSTRACT:Y AND {update_bound}"
            ep.append((_epmc_task, (phase, item, full, args.epmc_cap, upd, args.epmc_update_cap, rd)))
            bag = _crossref_bag(item["query"])
            cr.append((_crossref_task, (phase, item, bag, args.crossref_rows,
                                        f"until-pub-date:{rd},has-abstract:true", "full", rd, "_full")))
            cr.append((_crossref_task, (phase, item, bag, args.crossref_rows,
                                        f"from-pub-date:{args.update_from},until-pub-date:{rd},has-abstract:true",
                                        "update", rd, "_update")))
    elif phase == "leaf_recall":
        for item in leaf_queries_epmc():
            full = f"({item['query']}) AND HAS_ABSTRACT:Y AND {full_bound}"
            ep.append((_epmc_task, (phase, item, full, args.leaf_epmc_cap, None, 0, rd)))
        for item in leaf_queries_crossref():
            cr.append((_crossref_task, (phase, item, item["query"], args.leaf_crossref_rows,
                                        f"until-pub-date:{rd},has-abstract:true", "full", rd, "")))
    else:
        raise ValueError(phase)
    return ep, cr


def assemble(phase: str, run_date: str, settings: dict, elapsed: float | None = None) -> dict:
    """Write 01_records_raw_<phase>.parquet, its summary and its query log from the cache."""
    rows, metas = [], []
    for src in ("europepmc", "crossref"):
        for p in sorted((HARVEST_CACHE / phase / src).glob("*.json.gz")):
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                obj = json.load(fh)
            metas.append(obj["meta"])
            rows += obj["rows"]
    if not rows:
        raise SystemExit(f"no cached results for phase {phase}")
    df = pd.DataFrame(rows)
    df = df[df["title"].astype(str).str.len() > 10].copy()
    df["harvest_phase"] = phase
    df["run_date"] = run_date
    for c in ("pmcid", "pmid", "pub_date", "window", "qid"):
        if c in df:
            df[c] = df[c].fillna("").astype(str)
    out = lib.OUT / f"01_records_raw_{phase}.parquet"
    df.to_parquet(out, index=False)
    log = pd.DataFrame(metas)
    log.to_csv(lib.OUT / f"01_query_log_{phase}.csv", index=False)
    summary = {
        "phase": phase,
        "run_date": run_date,
        "settings": settings,
        "n_queries_logged": int(len(log)),
        "queries_by_source_and_status": {f"{s}:{st}": int(n) for (s, st), n in
                                         log.groupby(["source", "status"]).size().items()},
        "europepmc_hit_count_total": int(log.loc[log["source"] == "europepmc", "hit_count"].fillna(0).sum()),
        "europepmc_queries_over_cap": int(((log["source"] == "europepmc") &
                                           (log["hit_count"].fillna(0) > log["cap"])).sum()),
        "n_raw_records": int(len(df)),
        "by_source": df["source_db"].value_counts().to_dict(),
        "by_window": df["window"].value_counts().to_dict() if "window" in df else {},
        "n_unique_doi": int(df.loc[df["doi"] != "", "doi"].nunique()),
        "year_range": [int(df["year"].min()), int(df["year"].max())] if df["year"].notna().any() else None,
        "elapsed_seconds": elapsed,
    }
    lib.save_json(summary, f"01_harvest_summary_{phase}.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2), flush=True)
    print(f"Saved -> {out}", flush=True)
    return summary


def run_legacy(args) -> None:
    """The original August phases, kept runnable for reproducibility."""
    grid = grid_queries()
    rows: list[dict] = []
    t0 = time.time()
    if args.phase == "epmc_crossref":
        def _one(item):
            got = []
            _hit, recs, _st = epmc_query(f"({item['query']}) AND HAS_ABSTRACT:Y", 700)
            got += [_epmc_row(w, item["label"], item["emotion_group"], item["query"]) for w in recs]
            _tot, items, _st = crossref_query(_crossref_bag(item["query"]), 100, f"until-pub-date:{args.run_date}")
            got += [_crossref_row(w, item["label"], item["emotion_group"], item["query"]) for w in items]
            return got
        with ThreadPoolExecutor(max_workers=args.epmc_workers) as pool:
            for fut in as_completed([pool.submit(_one, it) for it in grid]):
                rows += fut.result()
    else:  # openalex
        if not args.allow_openalex_search:
            raise SystemExit("OpenAlex search pages cost credits from a shared daily budget; "
                             "pass --allow-openalex-search to run this phase deliberately")
        for item in grid:
            for srt in ("cited_by_count:desc", "relevance_score:desc"):
                for w in openalex_query(item["query"], 100, sort=srt):
                    rows.append(_oa_row(w, item["label"], item["emotion_group"], item["query"]))
    out = lib.OUT / f"01_records_raw_{args.phase}.parquet"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out.name} exists (harvested {args.phase}); pass --overwrite to replace it")
    df = pd.DataFrame(rows)
    df = df[df["title"].astype(str).str.len() > 10]
    df["run_date"] = args.run_date
    df.to_parquet(out, index=False)
    lib.save_json({"phase": args.phase, "run_date": args.run_date, "n_raw_records": int(len(df)),
                   "elapsed_seconds": round(time.time() - t0, 1)},
                  f"01_harvest_summary_{args.phase}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="grid_update,leaf_recall",
                    help="comma list of grid_update, leaf_recall; or one legacy phase: epmc_crossref, openalex")
    ap.add_argument("--run-date", default=dt.date.today().isoformat(), help="upper date bound (inclusive)")
    ap.add_argument("--update-from", default="2026-07-01",
                    help="update window: first publication on or after this date")
    ap.add_argument("--indexed-from", default="2026-08-01",
                    help="update window: added to Europe PMC on or after this date")
    ap.add_argument("--epmc-cap", type=int, default=2000, help="grid: Europe PMC records per query (full range)")
    ap.add_argument("--epmc-update-cap", type=int, default=5000, help="grid: records per query (update window)")
    ap.add_argument("--leaf-epmc-cap", type=int, default=2000, help="leaf layer: Europe PMC records per block")
    ap.add_argument("--crossref-rows", type=int, default=100, help="grid: Crossref rows per query and window")
    ap.add_argument("--leaf-crossref-rows", type=int, default=50, help="leaf layer: Crossref rows per term")
    ap.add_argument("--epmc-workers", type=int, default=6)
    ap.add_argument("--sources", default="europepmc,crossref")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--allow-openalex-search", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    phases = [p.strip() for p in args.phase.split(",") if p.strip()]
    if any(p in ("epmc_crossref", "openalex") for p in phases):
        if len(phases) != 1:
            raise SystemExit("legacy phases run alone")
        run_legacy(args)
        return
    settings = {k: getattr(args, k) for k in ("run_date", "update_from", "indexed_from", "epmc_cap",
                                               "epmc_update_cap", "leaf_epmc_cap", "crossref_rows",
                                               "leaf_crossref_rows", "sources")}
    settings["user_agent"] = lib.USER_AGENT
    settings["emotion_block_leaf_layer"] = emotion_block()
    settings["design_block_leaf_layer"] = DESIGN_BLOCK
    settings["crossref_leaf_anchor"] = CROSSREF_LEAF_ANCHOR
    if args.assemble_only:
        for ph in phases:
            assemble(ph, args.run_date, settings)
        return

    sources = set(args.sources.split(","))
    ep_tasks, cr_tasks = [], []
    for ph in phases:
        e, c = build_tasks(ph, args)
        ep_tasks += e if "europepmc" in sources else []
        cr_tasks += c if "crossref" in sources else []
    print(f"[{dt.datetime.now():%H:%M:%S}] phases {phases}: {len(ep_tasks)} Europe PMC queries, "
          f"{len(cr_tasks)} Crossref queries | grid {len(grid_queries())}, "
          f"leaf blocks {len(leaf_terms.leaf_blocks())}", flush=True)

    t0 = time.time()
    done = {"europepmc": 0, "crossref": 0}
    fails: list[dict] = []
    lock = threading.Lock()

    def _report(meta: dict, total: int) -> None:
        with lock:
            done[meta["source"]] += 1
            if meta.get("status") not in ("ok", "partial"):
                fails.append(meta)
            n = done[meta["source"]]
            if n % 10 == 0 or n == total:
                print(f"  [{dt.datetime.now():%H:%M:%S}] {meta['source']}: {n}/{total} queries | "
                      f"last {meta['qid']} hits={meta.get('hit_count')} got={meta.get('n_retrieved')} "
                      f"{meta.get('status')} | failures {len(fails)} | {time.time() - t0:.0f}s", flush=True)

    def _crossref_worker():
        for fn, a in cr_tasks:
            _report(fn(*a), len(cr_tasks))

    crt = threading.Thread(target=_crossref_worker, daemon=True)
    crt.start()
    with ThreadPoolExecutor(max_workers=args.epmc_workers) as pool:
        futs = [pool.submit(fn, *a) for fn, a in ep_tasks]
        for f in as_completed(futs):
            _report(f.result(), len(ep_tasks))
    crt.join()

    elapsed = round(time.time() - t0, 1)
    if fails:
        print(f"{len(fails)} queries failed; re-run the same command to retry them (results are cached)",
              flush=True)
    for ph in phases:
        assemble(ph, args.run_date, settings, elapsed)


if __name__ == "__main__":
    main()
