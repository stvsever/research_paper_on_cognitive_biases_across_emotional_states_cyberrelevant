"""Stage 08: deterministic title-and-abstract screening.

Rules, applied in this order; a record is excluded by the first rule it fails, and that rule
is its logged reason, so the exclusion counts add up to the screened total.

  S1 non-research record type   errata, retractions, editorials, letters, comments, paratext,
                                peer reviews, datasets, components, reference entries, issues
  S2 not in English             language field present and not English
  S3 no title
  S4 outside the review context no security, privacy, misinformation, fraud, human-automation or
                                other online or digital decision term (terms.CONTEXTS, ONLINE_TERMS)
  S5 no bias construct          no named bias, heuristic or effect (taxonomy leaves and aliases,
                                catalogue terms, generic bias terms, or a '<word> bias | heuristic |
                                fallacy | illusion | paradox | blindness' pattern)
  S6 technical sense only       every bias or heuristic mention is statistical, methodological or
                                computational (selection bias, heuristic algorithm, heuristic
                                evaluation, algorithmic bias, ...)
  S7 no human judgment context  no human agent together with a judgment or decision term

Records without an abstract are screened on their title alone; the reason is tagged
'[title only]'. Passing records carry a priority tier for the paid assessment of stage 09:
1 = a multi-word leaf or catalogue construct is named; 2 = a '<word> bias/heuristic/...'
pattern only; 3 = only single-word construct terms (e.g. 'conformity', 'overreliance') or
only trait, state or theory terms (terms.TRAIT_STATE_TERMS); 4 = generic bias terms only.

Writes outputs/screening_log.csv.gz (one row per deduplicated record).

Bottom-up rounds (round 3) change two lexicons and keep every rule:
  S4 a term of any of the 13 context blocks (query terms plus the screening-only terms of
     terms.CONTEXT_SCREEN_EXTRA) in the title or abstract counts as cyber-relevant; round 2's
     ONLINE_TERMS list is not used;
  S5 the named-construct lexicon is the bias terms that were searched (generic and catalogue terms
     of round A, plus the snowball terms of later rounds, read from query_grid_terms.csv) and the
     unchanged '<word> bias | heuristic | ...' pattern; the v2 leaves and their aliases are not used.
The evidence column then has catalogue_terms and snowball_terms instead of leaf_terms, and
context_blocks (the blocks whose terms occur).
"""

from __future__ import annotations

import json
import re
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import csv  # noqa: E402
from collections import Counter  # noqa: E402

from common import BOTTOM_UP, OUT, norm_text  # noqa: E402
from terms import (  # noqa: E402
    CATALOGUE_TERMS, GENERIC_BIAS_TERMS, TRAIT_STATE_TERMS, all_context_terms, context_block_terms, leaf_surface_forms,
)

MIN_ABS = 150

EXCLUDED_TYPES = {
    "erratum", "retraction", "paratext", "peer-review", "dataset", "component", "journal-issue",
    "editorial", "letter", "grant", "supplementary-materials", "libguides", "standard",
    "reference-entry", "published erratum", "retraction of publication", "comment", "news",
    "retracted publication", "biography", "historical article", "interview", "lecture",
    "study-registration",
}
ENGLISH = {"", "en", "eng", "english"}

TECHNICAL = [
    r"(meta|hyper) ?heuristics?", r"heuristics? (algorithm|algorithms|search|method|methods|approach|approaches|"
    r"evaluation|evaluations|analysis|analyses|based|rule|rules|detection|technique|techniques|feature|features|"
    r"optimization|optimisation|function|functions|solution|solutions|procedure|procedures|model|models|scheme|"
    r"strategy for scheduling|scanning|engine|filter|filters|classifier|classifiers|checks?)",
    r"(selection|publication|sampling|nonresponse|non response|measurement|reporting|attrition|detection|"
    r"performance|confounding|estimation|attenuation|omitted variable|common method|recall|spectrum|"
    r"verification|lead time|algorithmic|algorithm|machine|model|dataset|data|label|annotation|"
    r"inductive|exposure|popularity|ai|statistical|systematic|risk of) bias(es)?",
    r"bias (variance|correction|corrected|term|terms|voltage|current|field|mitigation in (ai|machine learning|models))",
    r"risk of bias", r"unbiased estimat\w*", r"heuristically",
]
TECH_RE = re.compile(r"\b(" + "|".join(TECHNICAL) + r")\b")
PATTERN_RE = re.compile(r"\b([a-z]+) (bias|biases|heuristic|heuristics|fallacy|fallacies|illusion|illusions|"
                        r"paradox|blindness)\b")
PATTERN_STOP = {
    "a", "an", "the", "of", "and", "or", "to", "this", "that", "these", "those", "such", "any", "no", "for",
    "in", "on", "with", "as", "by", "from", "its", "their", "our", "his", "her", "cognitive", "systematic",
    "potential", "possible", "other", "various", "common", "known", "human", "decision", "judgment",
    "judgement", "reasoning", "behavioral", "behavioural", "simple", "general", "specific", "mental",
    "same", "certain", "several", "many", "some", "two", "three", "key", "main", "major", "strong", "weak",
    "significant", "positive", "negative", "high", "low", "new", "important", "different", "related",
    "implicit", "explicit", "unconscious", "conscious", "social", "psychological", "individual",
    "optical", "visual", "perceptual", "methodological", "statistical", "algorithmic", "technical",
    "is", "are", "was", "were", "be", "been", "using", "use", "used", "not", "without", "less", "more",
    "fairness", "racial", "gender", "political", "media", "news", "data", "model", "ai", "machine",
}
HUMAN_RE = re.compile(r"\b(participants?|users?|people|individuals?|employees?|consumers?|respondents?|students?|"
                      r"subjects|humans?|persons?|victims?|analysts?|operators?|citizens?|adults?|children|"
                      r"adolescents?|youth|clinicians?|physicians?|nurses?|managers?|investors?|voters?|readers?|"
                      r"viewers?|workers?|staff|public|customers?|patients?|experts?|novices?|professionals?|"
                      r"decision makers?|drivers?|pilots?|soldiers?|officers?|employees|members|population|sample|"
                      r"crowdworkers?|volunteers?|recipients?|targets?|organi[sz]ations?)\b")
DECISION_RE = re.compile(r"\b(decisions?|decide\w*|decision making|judg\w*|choices?|choos\w*|chose\w*|beliefs?|"
                         r"believ\w*|trust\w*|credib\w*|percei\w*|percept\w*|susceptib\w*|vulnerab\w*|reason\w*|"
                         r"evaluat\w*|assess\w*|intentions?|intend\w*|behavio\w*|complian\w*|comply\w*|disclos\w*|"
                         r"shar\w*|click\w*|detect\w*|discern\w*|accura\w*|risk\w*|respon\w*|reli\w*|adopt\w*|"
                         r"accept\w*|preferen\w*|attitud\w*|estimat\w*|confiden\w*|recogni\w*|verif\w*)\b")


def _phrase_regex(phrases: list[str]) -> re.Pattern:
    alts = sorted({p for p in phrases if p}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(a) for a in alts) + r")\b")


NEVER_RE = re.compile(r"(?!x)x")


def _searched_terms() -> tuple[list[str], list[str]]:
    """Bottom-up rounds: (catalogue terms of round A, snowball terms of later rounds), normalised."""
    cat, snow = [], []
    path = OUT / "query_grid_terms.csv"
    for row in csv.DictReader(open(path)) if path.exists() else []:
        if row["source"] == "generic":
            continue
        for t in row["terms"].split(" | "):
            (cat if row["source"] == "catalogue" else snow).append(norm_text(t))
    return sorted(set(cat)), sorted(set(snow) - set(cat))


if BOTTOM_UP:
    _CAT, _SNOW = _searched_terms()
    LEAF_RE = _phrase_regex(_SNOW) if _SNOW else NEVER_RE      # snowball terms (rounds B, C, ...)
    CAT_RE = _phrase_regex(_CAT)
    EV_FIRST = "snowball_terms"
    BLOCK_RES = {b: _phrase_regex(ts) for b, ts in context_block_terms().items()}
else:
    LEAF_FORMS = leaf_surface_forms()
    LEAF_RE = _phrase_regex([f for forms in LEAF_FORMS.values() for f in forms])
    CAT_RE = _phrase_regex([norm_text(t) for t, _ in CATALOGUE_TERMS])
    EV_FIRST = "leaf_terms"
    BLOCK_RES = {}
GEN_RE = _phrase_regex([norm_text(t) for t in GENERIC_BIAS_TERMS] + ["heuristic", "heuristics", "biases", "bias"])
CTX_RE = _phrase_regex(all_context_terms())


def screen_text(text: str, rtype: str, lang: str, title: str) -> tuple[str, str, int, dict]:
    """Return (decision, reason, tier, evidence) for one record."""
    t = norm_text(text)
    if rtype.strip().lower() in EXCLUDED_TYPES or any(x.strip().lower() in EXCLUDED_TYPES for x in rtype.split(";")):
        return "exclude", "S1 non-research record type", 0, {}
    if lang.strip().lower() not in ENGLISH:
        return "exclude", "S2 not in English", 0, {}
    if not title.strip():
        return "exclude", "S3 no title", 0, {}
    ctx = sorted(set(CTX_RE.findall(t)))
    if not ctx:
        return "exclude", "S4 outside the review context (no security, online or automation decision term)", 0, {}
    cleaned = TECH_RE.sub(" ", t)
    leaf_hits = sorted(set(LEAF_RE.findall(cleaned)))
    cat_hits = sorted(set(CAT_RE.findall(cleaned)))
    pat_hits = sorted({f"{a} {b}" for a, b in PATTERN_RE.findall(cleaned) if a not in PATTERN_STOP})
    gen_hits = sorted(set(GEN_RE.findall(cleaned)))
    raw_any = bool(LEAF_RE.search(t) or CAT_RE.search(t) or PATTERN_RE.search(t) or GEN_RE.search(t))
    ev = {"context_terms": ctx[:8], EV_FIRST: leaf_hits[:12], "catalogue_terms": cat_hits[:8],
          "pattern_terms": pat_hits[:8], "generic_terms": gen_hits[:5]}
    if BLOCK_RES:
        ev["context_blocks"] = [b for b, rx in BLOCK_RES.items() if rx.search(t)]
    if not (leaf_hits or cat_hits or pat_hits or gen_hits):
        if raw_any:
            return "exclude", "S6 technical or statistical sense of bias or heuristic only", 0, ev
        return "exclude", "S5 no bias, heuristic or effect construct named", 0, ev
    # A bare 'bias' or 'biases' with nothing more specific is not a named construct.
    if not (leaf_hits or cat_hits or pat_hits) and set(gen_hits) <= {"bias", "biases"}:
        return "exclude", "S5 no bias, heuristic or effect construct named", 0, ev
    if not (HUMAN_RE.search(t) and DECISION_RE.search(t)):
        return "exclude", "S7 no human judgment or decision context", 0, ev
    strong = [h for h in leaf_hits + cat_hits if " " in h and h not in TRAIT_STATE_TERMS]
    if strong:
        tier = 1
    elif pat_hits:
        tier = 2
    elif leaf_hits or cat_hits:
        tier = 3
    else:
        tier = 4
    return "include", "", tier, ev


def main() -> None:
    df = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False)
    rows = []
    for r in df.itertuples(index=False):
        has_abs = len(r.abstract) >= MIN_ABS
        text = f"{r.title} . {r.abstract if has_abs else ''}"
        decision, reason, tier, ev = screen_text(text, r.type, r.language, r.title)
        if decision == "exclude" and not has_abs and reason[:2] in {"S4", "S5", "S6", "S7"}:
            reason = f"{reason} [title only]"
        rows.append({"record_id": r.record_id, "doi": r.doi, "openalex_id": r.openalex_id, "title": r.title,
                     "has_abstract": has_abs, "decision": decision, "reason": reason, "tier": tier,
                     "evidence": json.dumps(ev, ensure_ascii=False)})
    log = pd.DataFrame(rows)
    log.to_csv(OUT / "screening_log.csv.gz", index=False, compression="gzip")
    inc = log[log.decision == "include"]
    out = {
        "records_screened": len(log),
        "excluded": int((log.decision == "exclude").sum()),
        "excluded_by_reason": log[log.decision == "exclude"]["reason"].value_counts().sort_index().to_dict(),
        "passed_screening": len(inc),
        "passed_with_abstract": int(inc.has_abstract.sum()),
        "passed_title_only": int((~inc.has_abstract).sum()),
        "passed_by_tier": inc["tier"].value_counts().sort_index().to_dict(),
        "passed_with_abstract_by_tier": inc[inc.has_abstract]["tier"].value_counts().sort_index().to_dict(),
    }
    if BLOCK_RES:   # bottom-up rounds: records passed, by context block (a record can name several blocks)
        blocks = Counter(b for e in inc.evidence for b in json.loads(e).get("context_blocks", []))
        out["passed_by_context_block"] = dict(blocks.most_common())
    assert out["excluded"] + out["passed_screening"] == out["records_screened"]
    assert sum(out["excluded_by_reason"].values()) == out["excluded"]
    (OUT / "screening_counts.json").write_text(json.dumps(out, indent=1, default=int))
    print(json.dumps(out, indent=1, default=int))


if __name__ == "__main__":
    main()
