"""Stage 18.1 - Systematic multi-source record harvest.

Builds a structured Boolean query grid over (emotion construct block x cognitive
bias family) and executes it against OpenAlex and Europe PMC, plus a
cyber-specific query block. Every raw record is stored with its provenance so
that the identification step of the PRISMA flow is fully auditable.

Usage:  python3 src/meta_analysis/01_harvest_records.py [--per-query 200]
"""

from __future__ import annotations

import argparse
import importlib.util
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

OPENALEX = "https://api.openalex.org/works"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CROSSREF = "https://api.crossref.org/works"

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


SESSION = requests.Session()
SESSION.headers.update({"User-Agent": f"cbias-meta-analysis/1.0 (mailto:{lib.MAILTO})",
                        "Accept": "application/json"})
OA_MIN_INTERVAL = 0.35  # stay inside the OpenAlex polite-pool rate budget
_last_oa = [0.0]


SESSION = requests.Session()
SESSION.headers.update({"User-Agent": f"cbias-meta-analysis/1.0 (mailto:{lib.MAILTO})",
                        "Accept": "application/json"})
_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=64, max_retries=0)
SESSION.mount("https://", _ADAPTER)

OA_STATE = {"enabled": True, "consecutive_429": 0}
OA_MIN_INTERVAL = 1.2  # OpenAlex prices requests by result volume; keep a steady, small-page cadence
_oa_last = [0.0]
_LOCK = threading.Lock()


def openalex_query(query: str, per_page: int, mailto: str,
                   sort: str = "cited_by_count:desc") -> list[dict]:
    """OpenAlex is queried opportunistically; it enforces a per-client request
    budget and is disabled for the remainder of the run once that budget is
    exhausted, so the harvest degrades gracefully to the other sources.

    Two sort orders are used per query: citation rank surfaces the canonical
    emotion-and-judgment literature, relevance rank surfaces recent work."""
    with _LOCK:
        if not OA_STATE["enabled"]:
            return []
    params = {
        "filter": f"title_and_abstract.search:{query},type:article,has_abstract:true",
        "per-page": min(per_page, 200),
        "sort": sort,
        "mailto": mailto,
        "select": "id,doi,title,publication_year,abstract_inverted_index,cited_by_count,"
                  "primary_location,open_access,type,language,authorships",
    }
    for attempt in range(4):
        gap = OA_MIN_INTERVAL - (time.time() - _oa_last[0])
        if gap > 0:
            time.sleep(gap)
        try:
            r = SESSION.get(OPENALEX, params=params, timeout=60)
            _oa_last[0] = time.time()
            if r.status_code == 429:
                time.sleep(4.0 * (attempt + 1))
                with _LOCK:
                    OA_STATE["consecutive_429"] += 1
                    if OA_STATE["consecutive_429"] >= 12:
                        OA_STATE["enabled"] = False
                        return []
                continue
            r.raise_for_status()
            with _LOCK:
                OA_STATE["consecutive_429"] = 0
            return r.json().get("results", [])
        except Exception:  # noqa: BLE001
            _oa_last[0] = time.time()
            time.sleep(1.0 * (attempt + 1))
    return []


def epmc_query(query: str, target: int) -> list[dict]:
    """Cursor-paged Europe PMC retrieval (MEDLINE + PMC + preprint sources)."""
    out: list[dict] = []
    cursor = "*"
    while len(out) < target:
        params = {
            "query": f"({query}) AND HAS_ABSTRACT:Y",
            "format": "json", "pageSize": 100, "resultType": "core", "cursorMark": cursor,
        }
        got = None
        for attempt in range(3):
            try:
                r = SESSION.get(EPMC, params=params, timeout=75)
                r.raise_for_status()
                got = r.json()
                break
            except Exception:  # noqa: BLE001
                time.sleep(1.0 * (attempt + 1))
        if not got:
            break
        page = got.get("resultList", {}).get("result", [])
        out += page
        nxt = got.get("nextCursorMark", "")
        if not page or not nxt or nxt == cursor:
            break
        cursor = nxt
    return out[:target]


def crossref_query(query: str, rows: int) -> list[dict]:
    """Crossref relevance search: adds economics, HCI and security venues that
    are outside the MEDLINE-indexed corpus."""
    params = {
        "query.bibliographic": query.replace('"', "").replace(" AND ", " ").replace(" OR ", " "),
        "rows": min(rows, 100),
        "select": "DOI,title,abstract,issued,container-title,is-referenced-by-count,type,author",
        "mailto": lib.MAILTO,
    }
    for attempt in range(3):
        try:
            r = SESSION.get(CROSSREF, params=params, timeout=60)
            r.raise_for_status()
            return r.json().get("message", {}).get("items", [])
        except Exception:  # noqa: BLE001
            time.sleep(1.0 * (attempt + 1))
    return []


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
    return {
        "source_db": "europepmc",
        "ext_id": w.get("id") or "",
        "doi": (w.get("doi") or "").lower(),
        "title": w.get("title") or "",
        "abstract": w.get("abstractText") or "",
        "year": int(w.get("pubYear") or 0) or None,
        "venue": w.get("journalTitle") or "",
        "citations": int(w.get("citedByCount") or 0),
        "language": "en",
        "oa_status": "oa" if w.get("isOpenAccess") == "Y" else "",
        "first_author": (w.get("authorString") or "").split(",")[0].split()[0] if w.get("authorString") else "",
        "pmcid": w.get("pmcid") or "",
        "pmid": w.get("pmid") or "",
        "q_family": fam,
        "q_emotion_group": emo,
        "query": query,
    }


def _crossref_row(w: dict, fam: str, emo: str, query: str) -> dict:
    title = (w.get("title") or [""])[0]
    abst = re.sub(r"<[^>]+>", " ", w.get("abstract") or "")
    abst = re.sub(r"\s+", " ", abst).strip()
    issued = ((w.get("issued") or {}).get("date-parts") or [[None]])[0]
    auth = w.get("author") or []
    return {
        "source_db": "crossref",
        "ext_id": w.get("DOI", ""),
        "doi": (w.get("DOI") or "").lower(),
        "title": title,
        "abstract": abst,
        "year": issued[0] if issued and issued[0] else None,
        "venue": (w.get("container-title") or [""])[0],
        "citations": int(w.get("is-referenced-by-count") or 0),
        "language": w.get("language") or "",
        "oa_status": "",
        "first_author": (auth[0].get("family") or "") if auth else "",
        "q_family": fam,
        "q_emotion_group": emo,
        "query": query,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", type=int, default=100, help="OpenAlex records per query and sort order")
    ap.add_argument("--epmc-per-query", type=int, default=700, help="Europe PMC records per query")
    ap.add_argument("--crossref-per-query", type=int, default=100, help="Crossref records per query")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--phase", choices=["all", "epmc_crossref", "openalex"], default="all",
                    help="Retrieval phase; OpenAlex runs sequentially under its own rate budget")
    args = ap.parse_args()

    grid: list[tuple[str, str, str]] = []
    for fam, bterms in BIAS_QUERY_TERMS.items():
        bpart = " OR ".join(f'"{t}"' for t in bterms)
        for emo, eterms in EMOTION_GROUPS.items():
            epart = " OR ".join(f'"{t}"' for t in eterms)
            grid.append((fam, emo, f"({epart}) AND ({bpart})"))
    for fam, q in CYBER_QUERIES:
        grid.append((fam, "cyber_context", q))
    for fam, q in PARADIGM_QUERIES:
        grid.append((fam, "paradigm", q))

    print(f"Query grid: {len(grid)} structured queries "
          f"({len(BIAS_QUERY_TERMS)} families x {len(EMOTION_GROUPS)} emotion groups "
          f"+ {len(CYBER_QUERIES)} cyber-context + {len(PARADIGM_QUERIES)} paradigm queries)", flush=True)

    rows: list[dict] = []
    t0 = time.time()

    if args.phase in ("all", "epmc_crossref"):
        def _one(item):
            fam, emo, q = item
            got: list[dict] = []
            for w in epmc_query(q, args.epmc_per_query):
                got.append(_epmc_row(w, fam, emo, q))
            for w in crossref_query(q, args.crossref_per_query):
                got.append(_crossref_row(w, fam, emo, q))
            return got

        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_one, item) for item in grid]
            for fut in as_completed(futures):
                rows += fut.result()
                done += 1
                if done % 20 == 0 or done == len(grid):
                    print(f"  [epmc+crossref] {done}/{len(grid)} queries | {len(rows)} records | "
                          f"{time.time()-t0:.0f}s", flush=True)

    if args.phase in ("all", "openalex"):
        for i, (fam, emo, q) in enumerate(grid, 1):
            for srt in ("cited_by_count:desc", "relevance_score:desc"):
                for w in openalex_query(q, args.per_query, lib.MAILTO, sort=srt):
                    rows.append(_oa_row(w, fam, emo, q))
            if i % 20 == 0 or i == len(grid):
                print(f"  [openalex] {i}/{len(grid)} queries | {len(rows)} records | "
                      f"{time.time()-t0:.0f}s | budget={'ok' if OA_STATE['enabled'] else 'exhausted'}",
                      flush=True)

    df = pd.DataFrame(rows)
    df = df[df["title"].astype(str).str.len() > 10]
    suffix = "" if args.phase == "all" else f"_{args.phase}"
    out = lib.OUT / f"01_records_raw{suffix}.parquet"
    df.to_parquet(out, index=False)
    summary = {
        "phase": args.phase,
        "n_queries": len(grid),
        "n_raw_records": int(len(df)),
        "by_source": df["source_db"].value_counts().to_dict(),
        "openalex_available": OA_STATE["enabled"],
        "n_unique_doi": int(df.loc[df["doi"] != "", "doi"].nunique()),
        "year_range": [int(df["year"].min()), int(df["year"].max())] if df["year"].notna().any() else None,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    lib.save_json(summary, f"01_harvest_summary{suffix}.json")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
