"""Stage 18.3 - Title/abstract screening by a transparent weighted heuristic.

Every unique record is scored on five evidence axes and two exclusion axes.
The rule set is deterministic, fully auditable, and applied identically to all
records; it produces (a) an include/exclude decision at title-abstract level,
(b) provisional bias-family and emotion-block assignments that structure the
subsequent extraction, and (c) an extraction priority ordering.

Axes
----
emotion    distinct emotion-construct blocks detected (title hits doubled)
bias       distinct bias families detected via the 333-term construct lexicon
design     primary-study design markers (random assignment, conditions, induction)
quant      reported inferential statistics that can carry an effect size
human      human-participant markers
penalty    non-primary genre, non-human subjects, off-target "bias" senses

Usage:  python3 src/meta_analysis/03_screen_title_abstract.py [--min-score 6]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

DESIGN_MARKERS = [
    "randomly assigned", "random assignment", "randomised", "randomized",
    "between subjects", "within subjects", "experiment", "experimental condition",
    "control condition", "neutral condition", "mood induction", "emotion induction",
    "manipulation", "manipulated", "we induced", "induction procedure", "vignette",
    "participants completed", "participants were", "two conditions", "three conditions",
    "study 1", "study 2", "experiment 1", "experiment 2", "pre registered", "preregistered",
    "cross sectional survey", "longitudinal", "field study", "laboratory task",
]
HUMAN_MARKERS = [
    "participants", "subjects", "students", "undergraduates", "adults", "respondents",
    "sample of", "volunteers", "employees", "users", "n ", "men and women", "community sample",
]
QUANT_PATTERNS = [
    r"cohen'?s? ?d\b", r"hedges'? ?g\b", r"\bd\s*=\s*[-+]?\d", r"\bg\s*=\s*[-+]?\d",
    r"[ηε]\s*2|eta\s*(-|\s)?squared|partial eta|\bhp2\b|\bhp²\b|η²",
    r"\bf\s*\(\s*\d+\s*,\s*\d+(\.\d+)?\s*\)", r"\bt\s*\(\s*\d+(\.\d+)?\s*\)",
    r"\br\s*=\s*[-+]?\.?\d", r"[βb]\s*=\s*[-+]?\.?\d",
    r"odds ratio", r"\bor\s*=\s*\d", r"\bp\s*[<=>]\s*\.?\d", r"95\s*%?\s*(ci|confidence)",
    r"χ\s*2|chi[- ]squared?", r"\bz\s*=\s*[-+]?\d", r"effect size",
    r"standardi[sz]ed (mean )?difference", r"\bm\s*=\s*[-+]?\d+.*\bsd\s*=\s*\d",
    r"\bhedge", r"\bdz\s*=", r"\bd\s*′?\s*=\s*[-+]?\d",
]
GENRE_EXCLUDE = [
    "this review", "we review", "a review of", "systematic review", "meta analysis",
    "meta analytic review", "narrative review", "editorial", "commentary on", "book review",
    "this chapter", "conceptual framework paper", "study protocol", "protocol for a",
    "erratum", "corrigendum", "letter to the editor", "we propose a theory",
]
NONHUMAN_EXCLUDE = [
    " rats ", " rat ", " mice ", " mouse ", "rodent", "macaque", "primate", "zebrafish",
    "drosophila", "c elegans", "in vitro", "murine",
]
OFFTARGET_BIAS = [
    "algorithmic bias", "algorithm bias", "dataset bias", "data set bias", "publication bias",
    "sampling bias in", "spectral bias", "inductive bias", "model bias", "estimator bias",
    "bias correction of the estimator", "bias voltage", "bias current", "magnetic bias",
    "bias field", "forward bias", "reverse bias",
]

# Contrast markers: the study sets an emotional state against a comparison and
# reads out a judgment/bias outcome. This is the axis that separates usable
# emotion-as-predictor designs from intervention trials in which affect is the
# dependent variable.
PREDICTOR_MARKERS = [
    "mood induction", "emotion induction", "affect induction", "induced anger", "induced fear",
    "induced sadness", "induced anxiety", "induced positive", "induced negative", "emotion was induced",
    "incidental emotion", "incidental affect", "carryover", "after the induction", "emotional state",
    "compared with a neutral", "compared to a neutral", "relative to neutral", "versus neutral",
    "neutral condition", "neutral control", "control mood", "stress condition", "stressed participants",
    "trier social stress", "tsst", "cold pressor", "threat condition", "anxious participants",
    "angry participants", "high anxious", "low anxious", "state anxiety was", "manipulated emotion",
    "emotional manipulation", "affective manipulation", "film clip", "film clips", "autobiographical recall",
    "velten", "imagery induction", "emotion condition", "affect condition", "mood condition",
    "predicted greater", "predicted higher", "was associated with greater", "was associated with higher",
    "predicted susceptibility", "moderated the effect of", "as a function of emotion",
]
OUTCOME_MARKERS = [
    "reduce anxiety", "reduced anxiety", "reducing anxiety", "reduce stress", "reduced stress",
    "reduce depression", "reduced depressive", "improve wellbeing", "improve well being",
    "intervention reduced", "treatment reduced", "therapy", "psychotherapy", "mindfulness based",
    "mbsr", "cognitive behavioural therapy", "cognitive behavioral therapy", "randomised controlled trial of",
    "randomized controlled trial of", "training programme", "training program reduced",
    "bias modification training", "abmt", "efficacy of the intervention", "clinical trial",
    "symptom severity", "patients with", "waitlist", "placebo controlled trial",
]

# High-precision paradigm detectors. A record scores here only when the abstract
# states an emotion-as-predictor contrast whose read-out is a judgment, choice or
# bias measure: the exact design the benchmark needs.
EMO = (r"(anger|angry|fear\w*|anxi\w+|sad\w*|disgust\w*|happ\w+|joy\w*|guilt\w*|sham\w+|"
       r"embarrass\w*|pride|proud|gratitude|awe|nostalgi\w*|envy|jealous\w*|contempt|"
       r"stress\w*|frustrat\w+|loneli\w+|boredom|bored|hope\w*|relief|excite\w+|calm|"
       r"mood|affect(ive)?|emotion\w*|arousal|valence)")
OUT = (r"(bias(es|ed)?|judg\w+|decision\w*|choice\w*|risk (percept\w+|taking|estimate|attitude)|"
       r"evaluat\w+|memor\w+|recall|attention\w*|trust\w*|credibilit\w+|conform\w+|complian\w+|"
       r"persuas\w+|discount\w+|framing|anchor\w+|overconfiden\w+|confiden\w+ (judgment|calibration)|"
       r"disclos\w+|suscept\w+|accuracy|belief\w*|heuristic\w*|deception detection|"
       r"probabilit\w+ (estimate|judgment)|willingness to (pay|take|use|share))")
CORE_PARADIGM_PATTERNS = [
    rf"(induc\w+|manipulat\w+|prim\w+|elicit\w+)[^.]{{0,45}}{EMO}",
    rf"{EMO}[^.]{{0,25}}(condition|group|participants|prime|induction|state)[^.]{{0,120}}neutral",
    rf"neutral[^.]{{0,120}}{EMO}[^.]{{0,25}}(condition|group|prime|induction)",
    rf"effects? of[^.]{{0,45}}{EMO}[^.]{{0,70}} on [^.]{{0,70}}{OUT}",
    rf"{EMO}[^.]{{0,60}}(predict\w+|was associated with|were associated with|influenc\w+|"
    rf"modulat\w+|shape[ds]?|amplif\w+|attenuat\w+|increase[ds]?|decrease[ds]?)[^.]{{0,70}}{OUT}",
    rf"{OUT}[^.]{{0,70}}(as a function of|depend\w+ on|varie[ds] with|moderated by)[^.]{{0,45}}{EMO}",
    r"incidental (emotion|affect)",
    r"(mood|emotion|affect)[- ]congruen\w+",
    r"affect heuristic",
    r"carry[- ]?over effects? of (emotion|affect|mood)",
]

W = {"emotion": 2.0, "bias": 2.5, "design": 1.4, "quant": 3.0, "human": 0.8,
     "title_bonus": 2.0, "cyber_bonus": 1.5, "citation_bonus": 0.6,
     "predictor_bonus": 3.2, "outcome_penalty": 3.0, "core_paradigm_bonus": 4.5}

CYBER_TERMS = ["phishing", "cyber", "security warning", "social engineering", "password",
               "online fraud", "malware", "information security", "privacy", "misinformation",
               "fake news", "scam", "spam", "authentication", "data breach"]


def _hits(text: str, terms) -> list[str]:
    return [t for t in terms if t in text]


def build_matchers():
    bias_lex = lib.load_bias_lexicon()
    emo_blocks = lib.load_emotion_lexicon_blocks()
    bias_terms = {fam: [lib.norm_text(t) for t in v["terms"]] for fam, v in bias_lex.items()}
    emo_terms = {b: [lib.norm_text(t) for t in v["screen"]] for b, v in emo_blocks.items()}
    return bias_terms, emo_terms


def light_norm(s: str) -> str:
    """Lower-case and collapse whitespace but keep the punctuation that
    inferential statistics are written with (=, <, (, ), ., %)."""
    return re.sub(r"\s+", " ", (s or "").lower().replace("\u2013", "-").replace("\u2212", "-"))


def score_record(title: str, abstract: str, citations: int, bias_terms, emo_terms) -> dict:
    t_norm = lib.norm_text(title)
    full = lib.norm_text(f"{title}. {abstract}")
    stat_text = light_norm(f"{title}. {abstract}")

    fam_hits: dict[str, list[str]] = {}
    for fam, terms in bias_terms.items():
        h = _hits(full, terms)
        if h:
            fam_hits[fam] = h
    fam_title: dict[str, list[str]] = {}
    for fam, terms in bias_terms.items():
        h = _hits(t_norm, terms)
        if h:
            fam_title[fam] = h

    blk_hits: dict[str, list[str]] = {}
    for blk, terms in emo_terms.items():
        h = _hits(full, terms)
        if h:
            blk_hits[blk] = h
    blk_title = {b: _hits(t_norm, terms) for b, terms in emo_terms.items()}
    blk_title = {b: h for b, h in blk_title.items() if h}

    design = _hits(full, DESIGN_MARKERS)
    human = _hits(full, HUMAN_MARKERS)
    quant = [p for p in QUANT_PATTERNS if re.search(p, stat_text)]
    cyber = _hits(full, CYBER_TERMS)

    core = [i for i, pat in enumerate(CORE_PARADIGM_PATTERNS) if re.search(pat, stat_text)]
    predictor = _hits(full, [lib.norm_text(t) for t in PREDICTOR_MARKERS])
    outcome = _hits(full, [lib.norm_text(t) for t in OUTCOME_MARKERS])
    genre_bad = _hits(full, GENRE_EXCLUDE)
    nonhuman_bad = _hits(f" {full} ", NONHUMAN_EXCLUDE)
    offtarget = _hits(full, OFFTARGET_BIAS)

    score = (
        W["emotion"] * min(len(blk_hits), 4)
        + W["bias"] * min(len(fam_hits), 4)
        + W["design"] * min(len(design), 4)
        + W["quant"] * min(len(quant), 4)
        + W["human"] * min(len(human), 3)
        + W["title_bonus"] * (bool(fam_title) + bool(blk_title))
        + W["cyber_bonus"] * min(len(cyber), 2)
        + W["citation_bonus"] * min(np_log1p(citations), 4)
        + W["predictor_bonus"] * min(len(predictor), 3)
        + W["core_paradigm_bonus"] * min(len(core), 4)
    )
    penalty = (4.0 * len(genre_bad) + 6.0 * len(nonhuman_bad) + 2.5 * len(offtarget)
               + W["outcome_penalty"] * min(len(outcome), 3))
    score -= penalty

    # Deterministic decision rule for title/abstract screening.
    reasons = []
    if not blk_hits:
        reasons.append("no_emotion_construct")
    if not fam_hits:
        reasons.append("no_bias_construct")
    if not (design or human):
        reasons.append("no_primary_study_signal")
    if genre_bad:
        reasons.append("non_primary_genre")
    if nonhuman_bad:
        reasons.append("non_human_subjects")
    if offtarget and not fam_title:
        reasons.append("offtarget_bias_sense")
    if len(outcome) >= 2 and not predictor:
        reasons.append("affect_is_outcome_not_predictor")

    return {
        "score": round(float(score), 2),
        "n_emotion_blocks": len(blk_hits),
        "n_bias_families": len(fam_hits),
        "n_design": len(design),
        "n_quant": len(quant),
        "n_human": len(human),
        "n_cyber": len(cyber),
        "n_core_paradigm": len(core),
        "core_paradigm_ids": core,
        "n_predictor": len(predictor),
        "n_outcome": len(outcome),
        "predictor_terms": sorted(set(predictor))[:8],
        "penalty": round(float(penalty), 2),
        "emotion_blocks": sorted(blk_hits),
        "bias_families": sorted(fam_hits, key=lambda f: -len(fam_hits[f])),
        "top_bias_family": max(fam_hits, key=lambda f: (len(fam_title.get(f, [])), len(fam_hits[f])))
        if fam_hits else "",
        "bias_terms_matched": sorted({t for h in fam_hits.values() for t in h})[:12],
        "emotion_terms_matched": sorted({t for h in blk_hits.values() for t in h})[:12],
        "quant_patterns": len(quant),
        "exclude_reasons": reasons,
        "screen_decision": "include" if not reasons else "exclude",
    }


def np_log1p(x) -> float:
    import math
    return math.log1p(max(float(x or 0), 0.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-score", type=float, default=6.0)
    args = ap.parse_args()

    df = pd.read_parquet(lib.OUT / "02_records_dedup.parquet")
    bias_terms, emo_terms = build_matchers()

    recs = [
        score_record(r.title, r.abstract, r.citations, bias_terms, emo_terms)
        for r in df.itertuples()
    ]
    sc = pd.DataFrame(recs, index=df.index)
    out = pd.concat([df, sc], axis=1)
    out.loc[(out["screen_decision"] == "include") & (out["score"] < args.min_score),
            "screen_decision"] = "exclude"
    out.loc[(out["screen_decision"] == "exclude") & (out["exclude_reasons"].str.len() == 0),
            "exclude_reasons"] = out.loc[(out["screen_decision"] == "exclude") &
                                         (out["exclude_reasons"].str.len() == 0),
                                         "exclude_reasons"].map(lambda _: ["below_score_threshold"])

    out = out.sort_values(["screen_decision", "score"], ascending=[True, False])
    out["extraction_rank"] = range(1, len(out) + 1)
    out.to_parquet(lib.OUT / "03_records_screened.parquet", index=False)

    inc = out[out["screen_decision"] == "include"]
    reasons = Counter(r for rs in out.loc[out.screen_decision == "exclude", "exclude_reasons"] for r in rs)
    summary = {
        "min_score": args.min_score,
        "weights": W,
        "n_screened": int(len(out)),
        "n_included_title_abstract": int(len(inc)),
        "n_excluded_title_abstract": int(len(out) - len(inc)),
        "exclusion_reason_counts": dict(reasons),
        "score_quantiles_included": {
            q: float(inc["score"].quantile(v)) for q, v in
            {"p05": .05, "p25": .25, "p50": .5, "p75": .75, "p95": .95}.items()
        } if len(inc) else {},
        "included_by_top_family": inc["top_bias_family"].value_counts().to_dict(),
        "included_with_quant_stat": int((inc["n_quant"] > 0).sum()),
        "included_with_predictor_design": int((inc["n_predictor"] > 0).sum()),
        "included_core_paradigm": int((inc["n_core_paradigm"] > 0).sum()),
        "included_core_and_quant": int(((inc["n_core_paradigm"] > 0) & (inc["n_quant"] > 0)).sum()),
        "included_core_ge2": int((inc["n_core_paradigm"] >= 2).sum()),
        "included_cyber_context": int((inc["n_cyber"] > 0).sum()),
        "included_year_median": float(inc["year"].median()) if len(inc) else None,
    }
    lib.save_json(summary, "03_screening_summary.json")
    print(json.dumps(summary, indent=2)[:2500])


if __name__ == "__main__":
    main()
